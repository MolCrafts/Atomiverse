"""Check fixed Morse faces with the public fixed-wall replay."""

import json
import runpy
from pathlib import Path

from atomiverse.md import FixWallMorse

if __name__ == "__main__":
    root = Path(__file__).parent
    replay = runpy.run_path(str(root.parent / "wall-lj/replay_python.py"))["replay"]
    pins = (root / "lammps-20250722.jsonl").read_text().splitlines()
    assert len(pins) == 44
    for pin in map(json.loads, pins):
        assert pin["version"] == 20250722 and pin["style"] == "morse"
        replay(pin, wall_type=FixWallMorse, width=6)
    print("LAMMPS 20250722 wall/morse passed", flush=True)
