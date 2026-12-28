"""Check ordinary IP and EA against the complete restricted PySCF action."""

import json
import runpy
from pathlib import Path

import numpy as np
from atomiverse import scf

here = Path(__file__).parent
cvs = here.parent / "cvs-ip"
molecule = runpy.run_path(str(cvs / "check.py"))["molecule"]
water = next(
    p
    for p in map(json.loads, (cvs / "pyscf.jsonl").read_text().splitlines())
    if p["name"] == "water" and p["core"] == 5
)


def compare(pin, roots, residuals):
    n = pin["nstates"]
    assert n == pin["actual_count"] == len(roots) == len(residuals)
    assert len(pin["residual_norm_ha"]) == n
    assert all(0 <= x <= 1e-9 for x in [*residuals, *pin["residual_norm_ha"]])
    errors = np.abs(np.array(roots) - pin["omega_ev"])
    assert np.all(errors < 1e-4)
    assert np.all(np.abs(np.array(roots) / 27.211386245988 - pin["omega_ha"]) <= 1e-7)
    return errors.tolist()


for line in (here / "pyscf.jsonl").read_text().splitlines():
    p = json.loads(line)
    assert p["rhf_converged"] and p["ccsd_converged"] and p["eom_converged"]
    assert all(p["iterative_converged"])
    frame = molecule(p["angstrom"])
    rhf = scf.RHF("STO-3G", tol=1e-12, max_iter=300)
    rhf.conv_tol_grad = 1e-10
    cc = scf.CCSD(rhf, tol=1e-12, max_iter=300)
    result = getattr(cc, p["method"].replace("-", "_"))(frame, p["nstates"])
    assert result.converged and cc.converged() and rhf.converged()
    roots = result.energy_ev
    errors = compare(p, roots, result.residual_norm_ha)
    assert abs(result.e_corr_ha - p["e_corr_ha"]) < 1e-8
    assert abs(result.e_ccsd_ha - p["e_tot_ha"]) < 1e-8

    def neutral_total_matches(energy_ev):
        return abs(energy_ev / 27.211386245988 - result.e_ccsd_ha) < 1e-10

    assert neutral_total_matches(frame.meta["energy"])
    assert not neutral_total_matches(p["e_hf_ha"] * 27.211386245988)
    if p["geom"] == "water" and "ip_ev" in p:
        assert abs(roots[0] - 8.415727034061687) < 1e-4
        assert abs(result.e_ccsd_ha + 75.01246170149486) < 1e-6
        assert abs(result.e_ccsd_ha - water["total_ha"]) < 1e-8
        assert np.all(
            abs(np.array(roots) / 27.211386245988 - water["ip_ha"][: len(roots)]) < 1e-8
        )
    if p["geom"] == "h2":
        assert abs(roots[0] - 18.821245619413340) < 1e-4
        assert abs(result.e_ccsd_ha + 1.137283834497130) < 1e-6
    controls = [roots[:-1]]
    if "ea_ev" in p:
        controls.append([-x for x in roots])
    for wrong in controls:
        try:
            compare(p, wrong, result.residual_norm_ha)
        except AssertionError:
            continue
        raise AssertionError("charged-root negative control passed unexpectedly")
    print(
        json.dumps(
            dict(
                method=p["method"],
                geom=p["geom"],
                pyscf=p["pyscf"],
                ev=roots,
                error_ev=errors,
                corr_error_ha=result.e_corr_ha - p["e_corr_ha"],
                total_error_ha=result.e_ccsd_ha - p["e_tot_ha"],
                iterations=result.ccsd_iterations,
                residual_ha=result.residual_norm_ha,
                residual_delta_ha=(
                    np.array(result.residual_norm_ha) - p["residual_norm_ha"]
                ).tolist(),
            )
        )
    )
