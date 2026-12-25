"""Replay public Hessian clients against PySCF pins and optionally each other."""

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from check_fd_hessian import client_input

FIELDS = (
    "ZPE",
    "E_tot",
    "H_tot",
    "S_elec",
    "S_trans",
    "S_rot",
    "S_vib",
    "S_tot",
    "G_tot",
    "G_thermal",
)
# CODATA 2014, Eh = hbar² / (m_e a0²).
R = (
    1.38064852e-23
    * 9.10938356e-31
    * (0.52917721092e-10 * 2 * math.pi / 6.626070040e-34) ** 2
)


def run(client, case):
    args = [
        case[key] for key in ("temperature", "pressure_bar", "multiplicity", "sigma")
    ]
    data = client_input(case) + " " + " ".join(map(str, args))
    output = subprocess.check_output([client, "--rrho"], input=data, text=True)
    header, spectrum, thermal = output.splitlines()
    freq = list(map(float, spectrum.split()))
    np.testing.assert_equal(
        list(map(int, header.split())),
        [int(len(case["Z"]) == 2), sum(x < 0 for x in freq), len(freq)],
    )
    return freq, dict(zip(FIELDS, map(float, thermal.split()), strict=True))


def compare(actual, expected, label):
    np.testing.assert_allclose(
        actual, expected, rtol=1e-9, atol=0, equal_nan=False, err_msg=label
    )


def check(pin, clients):
    case = pin["input"]
    expected = {key: pin["thermo"][key][0] for key in FIELDS[:-1]}
    expected["G_thermal"] = expected["G_tot"] - pin["thermo"]["E0"][0]
    references = [(pin["frequency_cm1"], expected, "PySCF")]
    for client in clients:
        freq, result = run(client, case)
        label = f"{case['id']} {client}"
        print(
            json.dumps(
                {"client": client, "id": case["id"], "frequency_cm1": freq, **result},
                allow_nan=False,
            )
        )
        for spectrum, fields, source in references:
            compare(freq, spectrum, f"{label} {source} spectrum")
            for field in FIELDS:
                compare(result[field], fields[field], f"{label} {source} {field}")
        references.append((freq, result, "CPU"))
        t = case["temperature"]
        compare(result["H_tot"] - result["E_tot"], R * t, label)
        compare(result["G_tot"], result["H_tot"] - t * result["S_tot"], label)
        if case["id"] == "O2":
            for key, field, sign in (
                ("pressure_bar", "S_trans", -1),
                ("multiplicity", "S_elec", 1),
                ("sigma", "S_rot", -1),
            ):
                _, changed = run(client, {**case, key: 2 * case[key]})
                shift = sign * R * math.log(2)
                compare(changed[field] - result[field], shift, field)
                compare(changed["G_tot"] - result["G_tot"], -t * shift, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu")
    parser.add_argument("cuda", nargs="?")
    args = parser.parse_args()
    pins = Path(__file__).with_name("rrho_pyscf.jsonl")
    deck = pins.parents[3] / "tools/pyscf_oracle/rrho.json"
    clients = [args.cpu, args.cuda] if args.cuda else [args.cpu]
    for case, line in zip(
        json.loads(deck.read_text()), pins.read_text().splitlines(), strict=True
    ):
        pin = json.loads(line)
        np.testing.assert_equal(pin["input"], case)
        check(pin, clients)
