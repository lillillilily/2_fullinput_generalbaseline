"""Process measured NEFs with the frozen Green handoff; never synthesize GT."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diff_capture.green import RUNTIME, verify_runtime
HANDOFF = ROOT.parent / "00_prepare_cam_and_calibration/CaptureSim_Green_20261217"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="q_fhd_20261125 containing d0 ... d6")
    parser.add_argument("--output", type=Path, default=ROOT/"data/green_pairs")
    parser.add_argument("--sessions", nargs="+", default=[f"d{i}" for i in range(7)])
    args = parser.parse_args()
    runtime_digest = verify_runtime()
    # Calibration-generation tooling belongs to the original handoff, not the
    # model plugin. Verify that its identity and every file still match.
    if sha(HANDOFF/"SHA256SUMS") != runtime_digest:
        raise ValueError("Pair preparation handoff differs from model calibration")
    for line in (HANDOFF/"SHA256SUMS").read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        if sha(HANDOFF/relative.lstrip("*")) != expected:
            raise ValueError(f"Changed preparation source: {relative}")
    for name in args.sessions:
        if name not in [f"d{i}" for i in range(7)]:
            raise ValueError("Supported sessions: d0 ... d6")
        output = args.output/name
        if output.exists():
            raise FileExistsError(f"Refusing to replace existing pair: {output}")
        source = args.source/name
        paths = [source/"full.nef", *[source/f"shiftdot/{i:02d}.nef" for i in range(1,17)]]
        source_hashes = {str(p.resolve()): sha(p) for p in paths}
        print(f"Preparing measured {name}", flush=True)
        subprocess.run([sys.executable, str(HANDOFF/"make_pair.py"), str(source.resolve()),
                        str(output.resolve()), "--jobs", "2"], check=True)
        record = dict(domain="sensor_green_dn", shape=[540,960], dtype="<f4",
            runtime_sha256=runtime_digest, session=name, sources_sha256=source_hashes,
            black_sha256=sha(RUNTIME/"calibration/black.nef"),
            files_sha256={p.name:sha(p) for p in output.glob("*.DAT")},
            target="Measured 16-phase merge; no simulated target; no ISP")
        (output/"provenance.json").write_text(json.dumps(record,indent=2)+"\n")
        print(f"Saved {name}: {output}", flush=True)


if __name__ == "__main__":
    main()
