"""Replay public Hessian clients against PySCF pins and optionally each other."""

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from check_cartesian import molecular_frame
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


ATTRS = tuple("u_tot" if key == "E_tot" else key.lower() for key in FIELDS)
SHIFTS = (
    ("pressure_bar", "S_trans", -1),
    ("multiplicity", "S_elec", 1),
    ("sigma", "S_rot", -1),
)


def spring_system(case, device):
    import atomiverse as av
    import molpy
    from atomiverse.vibration import Hessian

    frame = molecular_frame(case["Z"], case["xyz"])
    frame.meta["units_style"] = "metal"
    frame["atoms"].insert("mass", np.asarray(case["mass"], dtype=float))
    bonds = molpy.Block()
    edges = np.asarray(case["edges"], dtype=np.uint32).reshape(-1, 2)
    for key, values in zip(("atomi", "atomj"), edges.T, strict=True):
        bonds.insert(key, values.copy())
    bonds.insert("type_id", np.zeros(len(edges), dtype=np.uint32))
    frame["bonds"] = bonds
    driver = Hessian(
        device=device,
        temperature=case["temperature"],
        pressure=case["pressure_bar"],
        multiplicity=case["multiplicity"],
        symmetry_number=case["sigma"],
    )
    driver.set_evaluator(av.BondHarmonic([case["k"] / 2], [case["rest"]]))
    return driver, frame


def record(case, device):
    driver, frame = spring_system(case, device)
    before = {
        (block, key): np.array(frame[block][key], copy=True)
        for block, keys in (
            ("atoms", ("x", "y", "z", "mass", "atomic_number")),
            ("bonds", ("atomi", "atomj", "type_id")),
        )
        for key in keys
    }
    box = np.array(frame.box.matrix, copy=True)
    result = driver.run(frame)
    np.testing.assert_array_equal(frame.box.matrix, box)
    for (block, key), values in before.items():
        np.testing.assert_array_equal(frame[block][key], values)
    np.testing.assert_equal(frame.meta["units_style"], "metal")
    cached = driver.last_result()
    for name in (*ATTRS, "frequencies", "n_atoms", "is_linear", "n_imaginary"):
        np.testing.assert_equal(getattr(result, name), getattr(cached, name))
    return dict(
        device=device,
        input=case,
        n_atoms=result.n_atoms,
        n_modes=len(result.frequencies),
        n_imaginary=result.n_imaginary,
        linear=result.is_linear,
        frequency_cm1=result.frequencies.tolist(),
        **{name: getattr(result, name) for name in ATTRS},
    )


def run(client, case):
    if isinstance(client, tuple):
        device, rows = client
        row = next(rows)
        np.testing.assert_equal(row["input"], case)
        freq = row["frequency_cm1"]
        n = len(case["Z"])
        np.testing.assert_equal(
            [
                row[key]
                for key in ("device", "n_atoms", "linear", "n_modes", "n_imaginary")
            ],
            [device, n, n == 2, len(freq), sum(x < 0 for x in freq)],
        )
        return freq, {key: row[name] for key, name in zip(FIELDS, ATTRS, strict=True)}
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
    np.testing.assert_equal(np.isfinite(actual).all(), True, err_msg=label)
    np.testing.assert_allclose(
        actual, expected, rtol=1e-9, atol=0, equal_nan=False, err_msg=label
    )


def check(pin, clients):
    case = pin["input"]
    expected = {key: pin["thermo"][key][0] for key in FIELDS[:-1]}
    expected["G_thermal"] = expected["G_tot"] - pin["thermo"]["E0"][0]
    references = [(pin["frequency_cm1"], expected, "PySCF")]
    shifts = {}
    for client in clients:
        freq, result = run(client, case)
        client_name = client[0] if isinstance(client, tuple) else client
        label = f"{case['id']} {client_name}"
        print(
            json.dumps(
                {
                    "client": client_name,
                    "id": case["id"],
                    "frequency_cm1": freq,
                    **result,
                },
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
        compare(result["G_thermal"], result["G_tot"], label)
        if case["id"] == "O2":
            for key, field, sign in SHIFTS:
                modes, changed = run(client, {**case, key: 2 * case[key]})
                compare(modes, freq, key)
                if key in shifts:
                    for name in FIELDS:
                        compare(changed[name], shifts[key][name], name)
                shifts[key] = changed
                shift = sign * R * math.log(2)
                compare(changed[field] - result[field], shift, field)
                compare(changed["G_tot"] - result["G_tot"], -t * shift, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--record", choices=("cpu", "cuda"))
    group.add_argument("--replay", action="store_true")
    parser.add_argument(
        "cpu", help="CPU executable, recording destination or CPU JSONL"
    )
    parser.add_argument("cuda", nargs="?")
    args = parser.parse_args()
    pins = Path(__file__).with_name("rrho_pyscf.jsonl")
    deck = pins.parents[3] / "tools/pyscf_oracle/rrho.json"
    if args.record and args.cuda:
        parser.error("record takes one destination")
    clients = [args.cpu, args.cuda] if args.cuda else [args.cpu]
    if args.replay:
        clients = [
            (device, iter(map(json.loads, Path(path).read_text().splitlines())))
            for device, path in zip(("cpu", "cuda"), clients)
        ]
    records = []
    for case, line, counts in zip(
        json.loads(deck.read_text()),
        pins.read_text().splitlines(),
        [(1, 0), (6, 0), (1, 0), (0, 0), (1, 1)],
        strict=True,
    ):
        pin = json.loads(line)
        np.testing.assert_equal(pin["input"], case)
        freq = pin["frequency_cm1"]
        np.testing.assert_equal((len(freq), sum(x < 0 for x in freq)), counts)
        if args.record:
            records.append(record(case, args.record))
            if case["id"] == "O2":
                for key, _, _ in SHIFTS:
                    records.append(record({**case, key: 2 * case[key]}, args.record))
        else:
            check(pin, clients)
    if args.record:
        Path(args.cpu).write_text(
            "".join(json.dumps(row, allow_nan=False) + "\n" for row in records)
        )
    if args.replay:
        for device, rows in clients:
            np.testing.assert_equal(list(rows), [], err_msg=device)
