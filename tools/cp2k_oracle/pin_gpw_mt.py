"""Print versioned JSON lines from the isolated GPW CP2K input decks."""

import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.periodic.isolated import mt_observables


def pin(path: Path) -> dict:
    exe = shutil.which("cp2k.psmp") or shutil.which("cp2k")
    if not exe:
        raise FileNotFoundError("CP2K is required on PATH")
    with TemporaryDirectory() as work:
        out = Path(work) / "output"
        version = subprocess.check_output([exe, "--version"], cwd=work, text=True)
        subprocess.run([exe, "-i", path.resolve(), "-o", out], cwd=work, check=True)
        result = mt_observables(out.read_text(), path.read_text())
        if result["version"] not in version:
            raise ValueError("CP2K version mismatch")
        return dict(case=path.stem, **result)


if __name__ == "__main__":
    if not sys.argv[1:]:
        sys.exit("Usage: pin_gpw_mt.py INPUT.inp ...")
    with ThreadPoolExecutor(max_workers=5) as pool:
        paths = list(map(Path, sys.argv[1:]))
        controls = {
            p.stem: pool.submit(pin, p.with_name("h2o_forces_periodic.inp"))
            for p in paths
            if p.stem == "h2o_forces_mt"
        }
        for record in pool.map(pin, paths):
            if record["case"] in controls:
                record["periodic"] = controls[record["case"]].result()
            print(json.dumps(record, allow_nan=False))
