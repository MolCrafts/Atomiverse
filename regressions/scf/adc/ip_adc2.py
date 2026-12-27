"""Replay the six PySCF ionization records via the public Python interface."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import ADC, RHF

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cuda", action="store_true", help="pair CUDA with CPU in FP64")
parser.add_argument("--ordinary-as-cvs", action="store_true")
args = parser.parse_args()
records = [
    json.loads(line)
    for line in Path(__file__).with_suffix(".jsonl").read_text().splitlines()
]
assert [(r["geom"], r["ncvs"], r["nstates"]) for r in records] == [
    ("water", None, 5),
    ("water", 1, 1),
    ("h2co", None, 5),
    ("h2co", 1, 1),
    ("h2co", 2, 2),
    ("h2co", 2, 114),
]

# Only PySCF reports normalized one-hole amplitudes. Oxygen is the deeper core.
oxygen, carbon = np.array(records[-1]["core_weights"])
assert np.argmax(carbon) == 0 and np.argmax(oxygen) == 49
np.testing.assert_allclose(
    [carbon[0], oxygen[49]],
    [0.8286922953403802, 0.7713308431004727],
    rtol=0,
    atol=1e-12,
)

for name, numbers, mass, y, z in [
    (
        "water",
        [8, 1, 1],
        [16.0, 1.0, 1.0],
        [0.0, 0.7572, -0.7572],
        [0.1173, -0.4692, -0.4692],
    ),
    (
        "h2co",
        [6, 8, 1, 1],
        [12.0, 16.0, 1.0, 1.0],
        [0.0, 0.0, 0.943, -0.943],
        [0.0, 1.21, -0.587, -0.587],
    ),
]:
    frame = molpy.Frame()
    atoms = molpy.Block()
    atoms.insert("x", np.zeros(len(numbers)))
    atoms.insert("y", np.array(y))
    atoms.insert("z", np.array(z))
    atoms.insert("mass", np.array(mass))
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(30.0)
    frame.meta["units_style"] = "electronic"
    rhf = RHF("STO-3G", charge=0, tol=1e-12, max_iter=200)
    rhf.conv_tol_grad = 1e-12
    rhf.run(frame)
    assert rhf.converged()
    energy = frame.meta["energy"]
    adc = ADC(rhf)
    methods = [("cpu", rhf, adc, ())]
    if args.cuda:
        from atomiverse import CudaRHF

        gpu = CudaRHF("STO-3G", charge=0, tol=1e-12, max_iter=200)
        methods.append(("cuda", gpu, ADC(gpu), (frame,)))
    saved = {
        key: np.array(frame["atoms"][key], copy=True)
        for key in ("x", "y", "z", "mass", "atomic_number")
    }
    for pin in records:
        if pin["geom"] != name:
            continue
        assert pin["converged"] and pin["adc_converged"]
        c, n = pin["ncvs"], pin["nstates"]
        for backend, reference, method, inputs in methods:
            control = args.ordinary_as_cvs and backend == methods[-1][0]
            if c is None or control:
                result = method.ip_adc2(*inputs, n_states=n)
            else:
                result = method.cvs_ip_adc2(*inputs, n_core=c, n_states=n)
            assert reference.converged()
            if backend == "cuda":
                assert reference.last_scf_on_device()
            rhf_energy = reference.energy()
            values = np.array(result.energy_ev)
            assert values.shape == (n,) and np.all(np.diff(values) >= 0)
            assert abs(reference.energy() - pin["e_tot_ha"]) <= 1e-6
            assert abs(result.e_corr_mp2_ha - pin["e_corr_mp2_ha"]) <= 1e-6
            error = np.abs(values - pin["ip_ev"])
            if not np.all(error < 1e-4):
                raise SystemExit(f"{name} core={c} IP mismatch {error.max()} eV")
            repeat = method.cvs_ip_adc2(
                *inputs, n_core=c or sum(numbers) // 2, n_states=n
            )
            assert reference.converged()
            if backend == "cuda":
                assert reference.last_scf_on_device()
            np.testing.assert_allclose(
                [reference.energy(), repeat.e_corr_mp2_ha, *repeat.energy_ev],
                [rhf_energy, result.e_corr_mp2_ha, *values],
                rtol=1e-9,
                atol=0,
            )
            paired = [rhf_energy, result.e_corr_mp2_ha, *values]
            assert np.isfinite(paired).all()
            if backend == "cpu":
                baseline = paired
            else:
                np.testing.assert_allclose(paired, baseline, rtol=1e-9, atol=0)
            for key, original in saved.items():
                np.testing.assert_array_equal(frame["atoms"][key], original)
            assert frame.meta["energy"] == energy
            print(
                json.dumps(
                    {
                        "backend": backend,
                        "geom": name,
                        "core": c,
                        "n": n,
                        "pyscf": pin["pyscf"],
                        "rhf_ha": rhf_energy,
                        "mp2_ha": result.e_corr_mp2_ha,
                        "energy_ev": result.energy_ev,
                        "max_error_ev": error.max(),
                    }
                )
            )
