"""Replay projected PySCF columns through the public CCSD handle."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import scf


def molecule(geometry):
    rows = [atom.split() for atom in geometry.split(";")]
    frame = molpy.Frame()
    atoms = molpy.Block()
    for pos, axis in enumerate("xyz", 1):
        atoms.insert(axis, np.array([float(r[pos]) for r in rows]))
    z = np.array([{"H": 1, "C": 6, "O": 8}[r[0]] for r in rows], dtype=np.uint32)
    atoms.insert("atomic_number", z)
    atoms.insert("mass", np.where(z == 1, 1.0, 2.0 * z))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(30.0)
    frame.meta["units_style"] = "electronic"
    return frame


if __name__ == "__main__":
    totals = {}
    for line in Path(__file__).with_name("pyscf.jsonl").read_text().splitlines():
        pin = json.loads(line)
        frame = molecule(pin["angstrom"])
        rhf = scf.RHF("STO-3G", tol=1e-12, max_iter=300)
        rhf.conv_tol_grad = 1e-10
        result = scf.CCSD(rhf, tol=1e-12, max_iter=300).cvs_eom_ip_ccsd(
            frame, pin["core"], len(pin["ip_ha"])
        )
        roots = np.array(result.energy_ev) / 27.211386245988
        error = np.abs(roots - pin["ip_ha"])
        print(
            json.dumps(
                dict(
                    name=pin["name"],
                    core=pin["core"],
                    ip=roots.tolist(),
                    error=error.tolist(),
                    residual=result.residual_norm_ha,
                    total=result.e_ccsd_ha,
                    iterations=result.ccsd_iterations,
                )
            ),
            flush=True,
        )
        assert result.converged and max(error) <= 1e-8
        assert abs(result.e_ccsd_ha - pin["total_ha"]) <= 1e-8
        assert abs(result.e_corr_ha - pin["corr_ha"]) <= 1e-8
        assert max(result.residual_norm_ha) <= 1e-9
        assert (
            abs(totals.setdefault(pin["name"], result.e_ccsd_ha) - result.e_ccsd_ha)
            < 1e-10
        )
        if pin["name"] == "water" and pin["core"] == 5:
            assert abs(roots[0] - 0.309272264117102) <= 1e-8
