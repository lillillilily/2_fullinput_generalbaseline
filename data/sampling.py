"""Split membership, PSF assignments and deterministic absolute crop plans."""

import hashlib
import json
import pathlib
import re

import numpy as np

from data.layout import ImageLayout


def file_digest(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SamplingProtocol:
    """Dataset manifests loaded once; no global Lab/Zemax mode switch."""

    def __init__(self, root: pathlib.Path, source: str):
        self.root = pathlib.Path(root)
        self.source = source
        self.manifest = json.loads(
            (self.root / "split_manifest.json").read_text()
        )
        self.assignments = {
            split: json.loads(
                (self.root / f"psf_assignments_{split}.json").read_text()
            )
            for split in ("train", "eval", "test")
        }
        self.psf_numbers = tuple(
            sorted(
                set(self.train_psf_pool())
                | {
                    self.assignment_number(item["psf_file"])
                    for split in ("eval", "test")
                    for item in self.assignments[split]["assignments"]
                }
            )
        )

    def assignment_number(self, label) -> int:
        if isinstance(label, int):
            return label
        pattern = r"psf_lab_(\d+)" if self.source == "lab" else r"psf(\d+)"
        match = re.fullmatch(pattern, pathlib.Path(label).stem)
        if match is None:
            raise ValueError(f"Unmapped PSF assignment: {label}")
        return int(match.group(1))

    def split_files(self, split: str) -> list[str]:
        return list(self.manifest["splits"][split]["files"])

    def train_psf_pool(self) -> tuple[int, ...]:
        return tuple(
            sorted(
                self.assignment_number(v)
                for v in self.assignments["train"]["psf_pool"]
            )
        )

    def condition_psf_numbers(self, split, filenames) -> list[int]:
        entries = self.assignments[split]["assignments"]
        by_name = {entry["file"]: entry["psf_file"] for entry in entries}
        if len(by_name) != len(entries):
            raise ValueError("Duplicate fixed-condition filenames")
        return [self.assignment_number(by_name[name]) for name in filenames]


def epoch_plan(names, psfs, seed, epoch, patch_size, layout=None):
    layout = layout or ImageLayout()
    bounds = layout.crop_bounds(patch_size)
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    return [
        dict(
            filename=names[int(i)],
            psf_number=int(rng.choice(psfs)),
            origin=[
                int(rng.integers(bounds[0][0], bounds[0][1] + 1)) * 4
                - layout.offset_yx[0],
                int(rng.integers(bounds[1][0], bounds[1][1] + 1)) * 4
                - layout.offset_yx[1],
            ],
        )
        for i in rng.permutation(len(names))
    ]


def prepare_protocol(sampling, dataset, crop_size):
    names = {s: sampling.split_files(s) for s in ("train", "eval", "test")}
    hashes = {
        s: {n: file_digest(dataset.path(n)) for n in names[s]} for s in names
    }
    return dict(
        train=names["train"],
        train_psfs=list(sampling.train_psf_pool()),
        validation=names["eval"],
        validation_psfs=sampling.condition_psf_numbers("eval", names["eval"]),
        test=names["test"],
        test_psfs=sampling.condition_psf_numbers("test", names["test"]),
        patch_size=crop_size,
        image_size_hw=list(dataset.image_size),
        content_sha256=hashes,
    )
