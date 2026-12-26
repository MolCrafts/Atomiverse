"""Replay the QE 7.6 Berry archive through the public PW Python API."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.pw import PW, BerryPolarization, GthPseudopotential, UpfPseudopotential

INPUTS = Path("tools/qe_oracle/inputs/pw-berry-phase")


def system(name, spin, displacement):
    data = json.loads((INPUTS / "cells.json").read_text())[name]
    cell = np.array(data["cell"])
    frac = np.array(data["positions"])
    frac[1, 2] += displacement
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))
    atoms = molpy.Block()
    for key, values in zip("xyz", (frac @ cell).T):
        atoms.insert(key, values.copy())
    if name == "h2":
        z, mass, potential = 1, 1.008, GthPseudopotential(1, "GTH-PBE-q1")
    else:
        z, mass, potential = (
            14,
            28.0855,
            UpfPseudopotential("tests/data/pw/Si_lda_nc.upf"),
        )
    atoms.insert("atomic_number", np.full(len(frac), z, dtype=np.uint32))
    atoms.insert("mass", np.full(len(frac), mass))
    frame["atoms"] = atoms
    method = PW(potentials=[potential], ecut_ry=15, k_mesh=2, xc="LSDA")
    method.fft_grid = [data["grid"]] * 3
    method.spin_polarized = spin == 2
    method.multiplicity = 1
    method.mix_beta = 0.3
    method.max_iter = 100
    method.tol = 1e-6
    return method, frame, cell


def distance(delta, quantum):
    delta = np.asarray(delta)
    return np.abs(delta - quantum * np.rint(delta / quantum))


def check(pin, result, cell):
    phases = pin["phases"]
    quantum = 2 if pin["spin"] == 1 and pin["cell"] != "h2" else 1
    assert [p["modulus"] for p in phases] == [quantum] * 3
    electronic = np.array([p["electronic"] for p in phases])
    total = np.array([p["total"] for p in phases])
    el_error = distance(result.p_el_frac - electronic, 2 if pin["spin"] == 1 else 1)
    total_error = distance(result.p_frac - total, quantum)
    energy_error = abs(result.energy_ry - pin["energy_ry"]) / 2
    print(
        json.dumps(
            {
                "cell": pin["cell"],
                "spin": pin["spin"],
                "delta": pin["displacement"],
                "qe": pin["version"],
                "error_ha": energy_error,
                "electronic_error_e": el_error.tolist(),
                "total_error_e": total_error.tolist(),
                "converged": result.scf_converged,
                "total_e": result.p_frac,
            }
        ),
        flush=True,
    )
    assert result.scf_converged and all(result.computed)
    assert energy_error <= 1e-5
    assert max(el_error) <= 0.01 and max(total_error) <= 0.01
    assert all(-quantum / 2 < v <= quantum / 2 for v in result.p_frac)
    np.testing.assert_allclose(
        np.array(result.phase_el) / np.pi, result.p_el_frac, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        result.dipole_e_ang, result.p_frac @ cell, atol=1e-9, rtol=0
    )


if __name__ == "__main__":
    ideal = {}
    for line in Path(__file__).with_name("qe-7.6.jsonl").read_text().splitlines():
        pin = json.loads(line)
        name, spin, delta = pin["cell"], pin["spin"], pin["displacement"]
        method, frame, cell = system(name, spin, delta)
        berry = BerryPolarization()
        if name in ("si2", "si2-metal"):
            occupied, empty = pin["edges_ev"]
            assert (empty > occupied) == (name == "si2" and delta != 0.02)
            if empty <= occupied:
                with np.testing.assert_raises_regex(ValueError, "band gap"):
                    berry.compute(method, frame)
                print(
                    json.dumps(
                        {
                            "qe": pin["version"],
                            "cell": name,
                            "spin": spin,
                            "delta": delta,
                            "rejected_overlap_ev": occupied - empty,
                        }
                    )
                )
                continue
        result = berry.compute(method, frame)
        check(pin, result, cell)
        if name != "si2":
            continue
        if not delta:
            ideal[spin] = result
            np.testing.assert_allclose(result.p_ion_frac, [1] * 3, atol=1e-9, rtol=0)
            assert max(distance(result.p_frac, 0.5)) < 0.05
        else:
            initial = ideal[spin]
            assert abs(result.p_ion_frac[2] - initial.p_ion_frac[2] - 4 * delta) <= 1e-9
            q = pin["phases"][2]["modulus"]
            assert distance(result.p_frac[2] - initial.p_frac[2], q) / delta < 0.5
            # Negative control: dropping the electronic term must fail the total gate.
            assert distance(result.p_ion_frac[2] - pin["phases"][2]["total"], q) > 0.01
