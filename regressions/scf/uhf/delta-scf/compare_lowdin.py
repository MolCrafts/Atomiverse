"""Check excited UHF populations through the public Python binding."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.scf import UHF


def check_population(actual, expected, pinned_sum, total):
    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0, equal_nan=False)
    actual_sum = actual.sum()
    np.testing.assert_allclose([actual_sum, pinned_sum], total, atol=1e-10, rtol=0)
    np.testing.assert_allclose(actual_sum, pinned_sum, atol=1e-10, rtol=0)


pending = {(i, style) for i in (6, 4, 3) for style in ("imom", "mom")}
for line in Path(__file__).with_name("lowdin.jsonl").read_text().splitlines():
    pin = json.loads(line)
    i, style = pin["from_mo"], pin["mom_style"]
    pending.remove((i, style))
    n2 = i == 6
    count = 7 if n2 else 5
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([7, 7] if n2 else [8, 1, 1], dtype=np.uint32))
    atoms.insert("mass", np.array([14., 14.] if n2 else [16., 1., 1.]))
    atoms.insert("x", np.zeros(2 if n2 else 3))
    atoms.insert("y", np.zeros(2) if n2 else np.array([0., .7572, -.7572]))
    atoms.insert("z", np.array([0., 1.0977] if n2 else [.1173, -.4692, -.4692]))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.)
    method = UHF("STO-3G", count, count, tol=1e-12, max_iter=200)
    method.conv_tol_grad = 1e-9
    result = method.delta_scf(frame, i, count, style, lowdin=True)
    if not (result.converged and pin["ground_converged"] and pin["converged"]):
        raise ValueError((i, style))
    np.testing.assert_allclose([result.e_ground, result.e_excited],
                               [pin["e_ground_ha"], pin["e_excited_ha"]], atol=1e-8, rtol=0)
    np.testing.assert_allclose(result.delta_e_ev, pin["delta_e_ev"], atol=1e-4, rtol=0)
    errors = {}
    for name in ("charge", "spin"):
        field = "lowdin_" + name
        actual = getattr(result, field)
        expected = pin[field]
        total = pin[name]
        pinned_sum = pin[name + "_sum"]
        check_population(actual, expected, pinned_sum, total)
        errors[name] = float(np.max(np.abs(actual - expected)))
        if i == 3:
            with np.testing.assert_raises(AssertionError):
                check_population(np.array(pin["ground_" + name]), expected, pinned_sum, total)
    print(json.dumps(dict(pyscf=pin["pyscf"], promotion=[i, count], style=style,
                          max_errors=errors)))
if pending:
    raise ValueError(f"Missing cases {pending}")
