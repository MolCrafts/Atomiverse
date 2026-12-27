"""Run the molecular DFTB+ pins, optionally time a high-spin O2 cluster."""

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DECKS = ROOT / "tools/tb_oracle/inputs/dftbplus"
PINS = ROOT / "regressions/semiempirical/dftb2/shell-spin.json"
HA = 27.211386245988
BOHR = 1 / 1.8897261245650618


def molecule(z, xyz):
    atoms = dict(zip("xyz", xyz.T, strict=True))
    atoms["atomic_number"] = np.asarray(z, dtype=np.uint32)
    frame = molpy.Frame({"atoms": atoms})
    frame.box = molpy.Box.cube(20.0 + np.ptp(xyz))
    frame.meta["units_style"] = "metal"
    return frame


def method(unpaired):
    d = av.DFTB2(av.DftbSkSet.mio, charge=0, multiplicity=unpaired + 1)
    d.boundary = av.DftbBoundary.cluster
    d.spin_w_ha = av.kDftbSpinConstantsPbeHa
    d.shell_resolved_spin = True
    d.scc_tol = 1e-10
    d.max_scc = 100
    return d


def check():
    for name, pin in json.loads(PINS.read_text()).items():
        xyz = np.loadtxt(DECKS / f"shell-spin-{name}/geo.gen", skiprows=2)[:, 2:]
        n = 1 if name == "no" else 2
        frame = molecule([6 + n, 8], xyz)
        d = method(n)
        force = d.forces(frame)
        spin = np.array(d.last_mulliken_spin())
        de = abs(d.last_energy() - HA * pin["energy_Ha"])
        df = np.max(abs(force.ravel() - np.array(pin["forces_Ha_bohr"]) * HA / BOHR))
        dm = np.max(abs(spin - pin["spin_e"]))
        print(
            json.dumps(
                dict(
                    case=name,
                    oracle=pin["version"],
                    energy_eV=d.last_energy(),
                    forces=force.tolist(),
                    spin=spin.tolist(),
                    errors=[de, df, dm],
                    iterations=d.last_scc_iterations(),
                    residual=d.last_scc_residual(),
                )
            ),
            flush=True,
        )
        assert de <= 1e-3 and df <= 1e-3 and dm <= 1e-5
        assert abs(spin.sum() - n) < 1e-10 and d.last_scc_residual() <= d.scc_tol
        if name == "no":
            table = d.spin_w_ha
            for row in table:
                pp = row.w_ha[1][1]
                row.w_ha = [[pp, pp], [pp, pp]]
            d.spin_w_ha = table
            d.forces(frame)
            error = max(abs(np.array(d.last_mulliken_spin()) - pin["spin_e"]))
            print(
                json.dumps(dict(control="Wpp", spin_error=error, oracle=pin["version"]))
            )
            assert error > 1e-5


def timing(side):
    origins = np.indices((side,) * 3).reshape(3, -1).T * 6.0
    xyz = np.repeat(origins, 2, axis=0)
    xyz[1::2, 0] += 1.21
    n = len(xyz)
    frame = molecule([8] * n, xyz)
    deck = (DECKS / "shell-spin-o2/dftb_in.hsd").read_text()
    deck = deck.replace(
        'Prefix = "./"', f'Prefix = "{os.environ["ATV_DFTBPLUS_SK_MIO"]}/"'
    )
    deck = deck.replace("UnpairedElectrons = 2", f"UnpairedElectrons = {n}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "geo.gen").write_text(
            f"{n} C\n O\n"
            + "".join(f"{i} 1 {x} {y} {z}\n" for i, (x, y, z) in enumerate(xyz, 1))
        )
        (path / "dftb_in.hsd").write_text(deck)
        print(
            json.dumps(
                dict(
                    atoms=n,
                    ao=4 * n,
                    load=os.getloadavg(),
                    threads=os.getenv("OMP_NUM_THREADS"),
                    blas=os.getenv("OPENBLAS_NUM_THREADS"),
                    both_scc_tol=1e-10,
                    max_scc=100,
                    unpaired=n,
                )
            ),
            flush=True,
        )
        for _ in range(5):
            d = method(n)
            start = time.perf_counter()
            force = d.forces(frame)
            elapsed = time.perf_counter() - start
            start = time.perf_counter()
            log = subprocess.run(
                ["dftb+"], cwd=tmp, text=True, stdout=subprocess.PIPE, check=True
            ).stdout
            oracle = time.perf_counter() - start
            version = re.search(r"DFTB\+ release .*", log)[0]
            detail = (path / "detailed.out").read_text()
            assert "SCC converged" in detail
            last = detail.split("iSCC")[-1].splitlines()[1].split()
            energy = float(detail.split("Total energy:")[-1].split()[0]) * HA
            lines = detail.split("Total Forces")[-1].strip().splitlines()
            ref = np.array([line.split()[1:4] for line in lines[:n]], float) * HA / BOHR
            print(
                json.dumps(
                    dict(
                        oracle=version,
                        t_s=elapsed,
                        t_oracle_s=oracle,
                        iterations=d.last_scc_iterations(),
                        residual=d.last_scc_residual(),
                        oracle_iterations=int(last[0]),
                        oracle_residual=float(last[-1]),
                        energy_error=abs(energy - d.last_energy()),
                        force_error=np.max(abs(force - ref)),
                    )
                ),
                flush=True,
            )
            assert (
                abs(energy - d.last_energy()) <= 1e-3
                and np.max(abs(force - ref)) <= 1e-3
            )
        print(json.dumps(dict(load=os.getloadavg())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--side", type=int, help="O2 molecules along each cluster axis for timing"
    )
    args = parser.parse_args()
    check()
    if args.side:
        timing(args.side)
