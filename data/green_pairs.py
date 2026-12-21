"""Verified measured sensor-G DAT pairs, distinct from the legacy ISP files."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from diff_capture.green import SHAPE


class GreenPairs:
    def __init__(self, root, sessions, runtime_digest, *, include_full=True, panel_files=None, session_dirs=None):
        self.items = {}
        self.panels = {}
        self.golden_positions = {}
        for name in sessions:
            directory = Path(session_dirs[name]) if session_dirs else Path(root)/name
            meta = json.loads((directory/"provenance.json").read_text())
            if meta.get("session",name) != name:
                raise ValueError(f"Session mismatch for {name}")
            if (meta.get("domain") != "sensor_green_dn" or meta.get("shape") != list(SHAPE)
                    or meta.get("dtype") != "<f4" or meta.get("runtime_sha256") != runtime_digest):
                raise ValueError(f"Incompatible Green pair provenance: {directory}")
            pair = []
            full_file = meta.get("full_file", "blur.DAT")
            for file in (full_file, "gt.DAT"):
                if file == full_file and not include_full:
                    pair.append(None)
                    continue
                path = directory/file
                if hashlib.sha256(path.read_bytes()).hexdigest() != meta["files_sha256"][file]:
                    raise ValueError(f"Modified pair: {path}")
                if path.stat().st_size != np.prod(SHAPE)*4:
                    raise ValueError(f"Invalid DAT dimensions: {path}")
                array = np.fromfile(path,"<f4").reshape(SHAPE)
                if not np.isfinite(array).all():
                    raise ValueError(f"Nonfinite DAT: {path}")
                pair.append(torch.from_numpy(array)[None,None])
            self.items[name] = tuple(pair)
            if panel_files is not None:
                from data.panel_codes import read_panel_codes
                self.panels[name] = read_panel_codes(panel_files[name])
                canonical = meta.get("panel",{}).get("file")
                if canonical:
                    source = directory/canonical
                    if hashlib.sha256(source.read_bytes()).hexdigest() != meta["files_sha256"][canonical]:
                        raise ValueError(f"Modified panel: {source}")
                    if not torch.equal(self.panels[name],read_panel_codes(source)):
                        raise ValueError(f"Panel codes do not match {name}")
                golden = directory/"GoldenPos_0.DAT"
                if hashlib.sha256(golden.read_bytes()).hexdigest() != meta["files_sha256"][golden.name]:
                    raise ValueError(f"Modified GoldenPos: {golden}")
                self.golden_positions[name] = golden

    def sample(self, name, device):
        return tuple(None if v is None else v.to(device) for v in self.items[name])

    def panel(self, name, device):
        return self.panels[name].to(device)
