"""Print closed-form harmonic mode pins for the OpenMM spring deck.

Run from the repository root with python -m tools.openmm_oracle.pin_normal_modes.
"""

import json
import platform

import numpy as np

from regressions.response.vibrations.check_fd_hessian import CM, HERE, spectrum

if __name__ == "__main__":
    for case in json.loads((HERE / "fd_hessian.json").read_text()):
        xyz = np.asarray(case["xyz"], dtype=float)
        mass = np.asarray(case["mass"], dtype=float)
        groups = [
            dict(
                eigenvalue=float(value),
                frequency_cm=float(np.sign(value) * np.sqrt(abs(value)) * CM),
                multiplicity=basis.shape[1],
                projector=(basis @ basis.T).tolist(),
            )
            for value, basis in spectrum(xyz, mass, case["k"])
        ]
        print(
            json.dumps(
                dict(
                    id=case["id"],
                    oracle="analytic harmonic springs, CODATA 2014",
                    python=platform.python_version(),
                    numpy=np.__version__,
                    groups=groups,
                ),
                allow_nan=False,
            )
        )
