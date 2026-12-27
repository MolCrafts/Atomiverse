"""Check neutral formaldehyde, water and H10 singlet excitations against PySCF."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import ADC, RHF

pins = [
    json.loads(line)
    for line in Path(__file__).with_suffix(".jsonl").read_text().splitlines()
]
assert [(pin["geom"], pin["method"], pin["nstates"]) for pin in pins] == [
    ("h2co", "adc2", 3),
    ("h2co", "adc2x", 3),
    ("h2co", "adc2", 4),
    ("h2co", "adc2x", 6),
    ("h2co-stretched", "adc2", 4),
    ("h2co-stretched", "adc2x", 4),
    ("h2co-short", "adc2", 8),
    ("h2co-short", "adc2x", 12),
    ("h2co", "adc2x", 32),
    ("water", "adc2", 10),
    ("water", "adc2x", 10),
    ("h10-ring", "adc2", 10),
    ("h10-ring", "adc2x", 10),
]
# Preserve the original short runs as diagnostics, including the skipped S3.
for pin, archived in zip(
    pins[:2],
    [
        (4.535317180049, 0.371358612315, 0.508095678166),
        (3.318442496747, 0.340446186583, 0.418603691330),
    ],
    strict=True,
):
    assert pin["converged"] and pin["adc_converged"] and pin["nstates"] == 3
    np.testing.assert_allclose(
        [pin["s1_ev"], *pin["excitation_ha"][1:]], archived, atol=1e-10, rtol=0
    )
for pin in pins[2:]:
    frame = molpy.Frame()
    atoms = molpy.Block()
    ring = pin["geom"] == "h10-ring"
    if ring:
        t = np.arange(10) * 2 * np.pi / 10
        radius = 1.4 / (2 * np.sin(np.pi / 10))
        x, y, z = radius * np.cos(t), radius * np.sin(t), np.zeros(10)
        mass, numbers = np.ones(10), [1] * 10
        singles = 25
        assert pin["adc_converged"]
    elif pin["geom"] == "water":
        y, z = [0.0, 0.757, -0.757], [0.0, 0.587, 0.587]
        mass, numbers = [16.0, 1.0, 1.0], [8, 1, 1]
        singles = 10
    else:
        distance = {"h2co": 1.21, "h2co-stretched": 1.30, "h2co-short": 1.15}[
            pin["geom"]
        ]
        y, z = [0.0, 0.0, 0.943, -0.943], [0.0, distance, -0.587, -0.587]
        mass, numbers = [12.0, 16.0, 1.0, 1.0], [6, 8, 1, 1]
        singles = 32
        assert pin["adc_converged"]
    atoms.insert("x", x if ring else np.zeros(len(numbers)))
    atoms.insert("y", np.array(y))
    atoms.insert("z", np.array(z))
    atoms.insert("mass", np.array(mass))
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(30.0)
    frame.meta["units_style"] = "electronic"

    tol = 1e-9 if ring else 1e-12
    rhf = RHF("STO-3G", charge=0, tol=tol, max_iter=200)
    rhf.conv_tol_grad = tol
    rhf.run(frame)
    assert rhf.converged()
    adc = ADC(rhf)
    energy = frame.meta["energy"]
    assert abs(rhf.energy() - pin["e_tot_ha"]) <= 1e-6
    if pin["geom"] == "h2co":
        assert abs(rhf.energy() + 112.353990369522) <= 1e-6
    assert pin["converged"]
    solve = getattr(adc, pin["method"])
    # Exercise the half and full singles count against the same wide search.
    counts = (16, 32) if pin["nstates"] == 32 else range(1, pin["nstates"] + 1)
    for n in counts:
        result = solve(n_states=n)
        roots = np.array(result.energy_ev)
        assert roots.shape == (n,) and np.isfinite(roots).all()
        assert np.all(np.diff(roots) >= 0)
        assert abs(result.e_corr_mp2_ha - pin["e_corr_mp2_ha"]) <= 1e-6
        error = np.abs(roots - pin["excitation_ev"][:n])
        assert np.all(error < 1e-4), (pin["method"], n, error)
        if pin["geom"] == "h2co":
            short = next(row for row in pins[:2] if row["method"] == pin["method"])
            assert abs(roots[0] - short["s1_ev"]) < 1e-4
            assert abs(result.e_corr_mp2_ha + 0.117214030417) <= 1e-6
        assert frame.meta["energy"] == energy
        print(
            json.dumps(
                dict(
                    geom=pin["geom"],
                    method=pin["method"],
                    pyscf=pin["pyscf"],
                    energy_ev=result.energy_ev,
                    max_error_ev=error.max(),
                    rhf_ha=rhf.energy(),
                    mp2_ha=result.e_corr_mp2_ha,
                )
            )
        )
    try:
        solve(singles + 1)
    except ValueError as exc:
        assert "n_states" in str(exc)
    else:
        raise AssertionError(f"Accepted more than {singles} states")
