"""Evaluate the published surface and integrate both downhill paths."""

import json
import platform
import sys
from pathlib import Path

chain = Path(__file__).resolve().parents[1] / "chain-of-states"
sys.path.insert(0, str(chain))
from pin_string_muller_brown import surface  # noqa: E402


def stationary_path(coefficients):
    def force(q):
        return surface(coefficients, *q, 0)[1][:2]

    def refine(q):
        result = root(force, q, tol=1e-12)
        assert np.linalg.norm(force(result.x)) < 1e-10
        h = np.zeros((2, 2))
        for amplitude, a, b, c, x, y in coefficients:
            u, v = result.x - (x, y)
            p = [2 * a * u + b * v, b * u + 2 * c * v]
            w = amplitude * np.exp(a * u * u + b * u * v + c * v * v)
            h += w * (np.outer(p, p) + [[2 * a, b], [b, 2 * c]])
        return result.x, np.linalg.eigh(h)

    saddle, (values, vectors) = refine([-0.822, 0.624])
    assert values[0] < 0 < values[1]
    mode = vectors[:, 0] * np.sign(vectors[1, 0])
    kick = 0.001
    wells = []
    for sign in [1, -1]:
        for tolerance in [1e-9, 1e-12]:
            sol = solve_ivp(
                lambda t, q: force(q),
                (0, 0.12),
                saddle + sign * kick * mode,
                method="DOP853",
                max_step=0.00025,
                rtol=tolerance,
                atol=tolerance * 0.01,
            )
            assert sol.success
            q, (curvature, _) = refine(sol.y[:, -1])
            assert curvature[0] > 0 and np.linalg.norm(q - sol.y[:, -1]) < 1e-6
            if tolerance == 1e-9:
                first = q
            else:
                assert np.linalg.norm(first - q) < 1e-10
        wells.append(
            dict(
                position=q.tolist(),
                energy=surface(coefficients, *q, 0)[0],
                curvature=curvature.tolist(),
            )
        )
    assert np.linalg.norm(q - wells[0]["position"]) > 0.5
    return dict(
        numpy=np.__version__,
        scipy=scipy.__version__,
        saddle=saddle.tolist(),
        curvature=values.tolist(),
        mode=mode.tolist(),
        kick=kick,
        wells=wells,
    )


if __name__ == "__main__":
    import numpy as np
    import scipy
    from scipy.integrate import solve_ivp
    from scipy.optimize import root

    deck = json.loads(Path(sys.argv[1]).read_text())
    source = json.loads((chain / "string_muller_brown.json").read_text())
    coefficients = source["coefficients"]
    x, y, z = deck["saddle"]
    kick = deck["controls"]["kick"]
    points = dict(
        saddle=deck["saddle"],
        forward=[x, y + kick, z],
        backward=[x, y - kick, z],
        **deck["minima"],
    )
    print(
        json.dumps(
            dict(
                formula="Muller-Brown-1979-v1",
                python=platform.python_version(),
                units="dimensionless",
                mass=1,
                refined=stationary_path(coefficients),
                coefficients=coefficients,
                tolerances=source["tolerances"],
                **deck,
                landmarks={
                    name: dict(position=p, values=surface(coefficients, *p))
                    for name, p in points.items()
                },
            ),
            allow_nan=False,
        )
    )
