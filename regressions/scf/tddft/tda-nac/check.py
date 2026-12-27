"""Public RHF/TDA replay against PySCF spin-determinant pins."""

import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np


def geometry(z, xyz, style="electronic"):
    frame = molpy.Frame()
    frame.meta["units_style"] = style
    frame.box = molpy.Box.cube(30.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.asarray(z, dtype=np.uint32))
    for key, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    return frame


def replay(pin):
    z, xyz, j = pin["z"], np.array(pin["xyz"]), pin["j"]
    frame = geometry(z, xyz)
    mf = av.RHF("STO-3G", tol=1e-12, max_iter=200)
    mf.conv_tol_grad = 1e-10
    mf.run(frame)
    assert mf.converged()
    cis = av.TDA(mf)
    original = cis.run(4).energy_ev
    result = cis.nac_vectors(frame, state_j=j)
    assert result.dtype == np.float64 and result.shape == xyz.shape
    error = abs(result.ravel() - pin["vector"])
    strength = cis.nac_strength(frame, 0, j)
    print(
        json.dumps(
            dict(
                case=pin["case"],
                pyscf=pin["pyscf"],
                j=j,
                vector=result.tolist(),
                norm=strength,
                max_error=error.max(),
                max_fraction=(error / pin["bound"]).max(),
            )
        ),
        flush=True,
    )
    assert (error <= pin["bound"]).all()
    assert abs(strength - pin["norm"]) <= pin["norm_bound"]
    np.testing.assert_array_equal(cis.nac_vectors(frame, j, 0), -result)
    np.testing.assert_array_equal(cis.run(4).energy_ev, original)
    np.testing.assert_array_equal(
        np.column_stack([frame["atoms"][k] for k in "xyz"]), xyz
    )
    if pin["case"] == "water-distorted" and j == 1:
        nano = geometry(z, xyz / 10, "nano")
        np.testing.assert_allclose(cis.nac_vectors(nano), 10 * result, rtol=1e-8)
        # Negative control: the previous formula equals the gap derivative
        # divided by the central gap. A single failing component rejects it.
        gaps = []
        for h in (0.002, -0.002):
            displaced = xyz.copy()
            displaced[0, 0] += h
            mf.run(geometry(z, displaced))
            assert mf.converged()
            gaps.append(np.diff(cis.run(2).energy_ev)[0])
        old = abs((gaps[0] - gaps[1]) / 0.004 / (original[1] - original[0]))
        assert abs(old - pin["vector"][0]) > pin["bound"][0]
        print(json.dumps(dict(rejected_gap_derivative=old, reference=pin["vector"][0])))


if __name__ == "__main__":
    for line in Path(__file__).with_name("pins.jsonl").read_text().splitlines():
        replay(json.loads(line))
