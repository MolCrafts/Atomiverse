"""Public PW Gamma DFPT case. See REFERENCE.md for units and qualification."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.pw import DfptPhonon, PW, UpfPseudopotential

here = Path(__file__).resolve().parent
pin = json.loads((here / "qe_gamma_si.jsonl").read_text())
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
for axis in "xyz":
    atoms.insert(axis, np.array([0., 5.43 / 4]))
atoms.insert("atomic_number", np.full(2, 14, np.uint32))
frame["atoms"] = atoms
frame.box = molpy.Box(molpy.core.Cell.matrix(
    [[0., 2.715, 2.715], [2.715, 0., 2.715], [2.715, 2.715, 0.]]
))
upf = here.parents[2] / "tests/data/pw/Si_lda_nc.upf"
pw = PW(potentials=[UpfPseudopotential(str(upf))], ecut_ry=10., k_mesh=2, xc="LSDA")
pw.max_iter = 200
dfpt = DfptPhonon()
dfpt.mix_beta = 0.7

for case in ("archive", "qe"):
    pw.tol, dfpt.response_tol, dfpt.cg_tol = (
        (1e-8, 1e-5, 1e-9) if case == "archive" else (1e-10, 1e-8, 1e-10)
    )
    pw.fft_grid = [0] * 3 if case == "archive" else pin["fft"]
    result = dfpt.compute(pw, frame)
    c = result.force_constants
    freq = result.frequencies
    residual = np.abs(c[:, :3] + c[:, 3:]).max()
    print(json.dumps(dict(case=case, qe=pin["ph"], frequencies_cm1=freq.tolist(),
                          c00=c[0, 0], row_sum=residual, asymmetry=result.max_asymmetry,
                          scf=result.scf_converged, response=result.response_converged)))
    assert result.scf_converged and result.response_converged
    assert result.max_asymmetry <= 1e-6 and residual <= 0.02
    assert np.max(np.abs(freq[:3])) <= 30
    assert 500 <= freq[3] <= freq[5] <= 650 and np.ptp(freq[3:]) <= 10
    if case == "archive":
        assert abs(c[0, 0] - 17.2393) <= 0.30
    else:
        reference = np.array(pin["force_constants_ry_bohr2"]) * 13.605693122994 / 0.529177210903**2
        print(json.dumps(dict(qe=pin["pw"], max_abs_ev_a2=np.max(np.abs(c - reference)))))
        np.testing.assert_allclose(c, reference, atol=0.30, rtol=0)
        np.testing.assert_allclose(freq[3:], pin["frequencies_cm1"][3:], atol=1., rtol=0)
