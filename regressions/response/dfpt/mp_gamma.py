"""Replay the restricted metallic Gamma matrices and optical modes against QE."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.pw import DfptPhonon, PW, UpfPseudopotential

here = Path(__file__).resolve().parent


def replay(pin):
    silicon = pin["element"] == "si"
    cell = (2.715 * (np.ones((3, 3)) - np.eye(3)) if silicon
            else np.diag([2.8637824638, 2.8637824638, 4.05]))
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, x in zip("xyz", cell.sum(axis=0) * (0.25 if silicon else 0.5)):
        atoms.insert(axis, np.array([0., x]))
    atoms.insert("atomic_number", np.full(2, 14 if silicon else 13, np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))
    upf = here.parents[2] / "tests/data/pw" / ("Si_lda_nc.upf" if silicon else "Al_pz_nc.upf")
    pw = PW(potentials=[UpfPseudopotential(str(upf))], ecut_ry=10., k_mesh=2, xc="LSDA")
    pw.fft_grid = pin["fft"]
    pw.smearing = "methfessel_paxton" if pin["smearing"] == "mp" else "gaussian"
    pw.degauss = 0.15 if silicon else 0.08
    pw.extra_bands = 16 if silicon else 11
    pw.max_iter = 200
    pw.tol = 1e-10
    dfpt = DfptPhonon()
    dfpt.mix_beta = 0.7
    dfpt.response_tol = 1e-8
    dfpt.cg_tol = 1e-10
    ground = pw.run(frame)
    result = dfpt.compute(pw, frame)
    c = result.force_constants
    freq = result.frequencies
    ref = np.array(pin["force_constants_ry_bohr2"]) * 13.605693122994 / 0.529177210903**2
    residual = np.abs(c[:, :3] + c[:, 3:]).max()
    print(json.dumps(dict(element=pin["element"], qe=pin["ph"], smearing=pw.smearing,
                          energy_ha=ground.energy_ha, error_ha=ground.energy_ha-pin["free_energy_ha"],
                          iterations=ground.iterations, frequencies_cm1=freq.tolist(),
                          max_abs_ev_a2=np.max(np.abs(c-ref)), row_sum=residual,
                          asymmetry=result.max_asymmetry, scf=result.scf_converged,
                          response=result.response_converged)), flush=True)
    assert ground.converged and result.scf_converged and result.response_converged
    assert abs(ground.energy_ha - pin["free_energy_ha"]) <= 1e-5
    assert abs(ground.n_elec_occ - pin["electrons"]) <= 1e-8
    assert result.max_asymmetry <= 1e-6 and residual <= 0.02
    assert np.max(np.abs(freq[:3])) <= 30
    if silicon:
        assert np.ptp(freq[3:]) <= 10
    np.testing.assert_allclose(c, ref, atol=0.30, rtol=0)
    np.testing.assert_allclose(freq[3:], pin["frequencies_cm1"][3:], atol=1., rtol=0)


if __name__ == "__main__":
    for line in (here / "qe_mp.jsonl").read_text().splitlines():
        replay(json.loads(line))
