"""Shared OpenMM deck, model conventions and pins for public replays."""

import json
import math
from pathlib import Path


def cases(model):
    root = Path(__file__).resolve().parent
    inputs_dir = root.parents[2] / "tools/openmm_oracle/inputs"
    deck = json.loads((inputs_dir / "gb_obc2.json").read_text())
    if model == "obc1":
        extra = json.loads((inputs_dir / "gb_obc1.json").read_text())
        deck["cases"].extend(extra["cases"])
        deck["gamma"] = extra["ace_coefficient"] / (4 * math.pi)
    pin_path = root.parent / f"gb_{model}" / "openmm.jsonl"
    pins = [json.loads(line) for line in pin_path.read_text().splitlines()]
    return deck, pins
