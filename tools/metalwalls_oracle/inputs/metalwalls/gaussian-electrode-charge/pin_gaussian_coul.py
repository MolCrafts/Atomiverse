"""Reed, Lanning & Madden, JCP 126, 084704 (2007), DOI 10.1063/1.2464084.

Closed-form metal-unit dimers. d = r0 - r1 after minimum imaging.
"""

import json
import platform
import sys
from pathlib import Path

import mpmath
from mpmath import mp

mp.dps = 80
deck = json.loads(Path(sys.argv[1]).read_text(), parse_float=mp.mpf)
K = mp.mpf("8.9875517923e9") * mp.mpf("1.602176634e-19") / mp.mpf("1e-10")
source = {
    "python": platform.python_version(),
    "mpmath": mpmath.__version__,
    "citation": __doc__.splitlines()[0],
    "metal_K": K,
    "dielectric": 1,
}


def emit(**values):
    print(json.dumps(source | values, default=lambda x: mp.nstr(x, 22)))


# E2 plate symmetry cancels the ion terms. Two same-plate edges,
# two opposed edges and two opposed diagonals remain, plus four self terms.
def plate(r):
    return mp.erf(r / mp.sqrt(2)) / r


factor = (plate(2) - plate(10) - plate(mp.sqrt(104)) + mp.sqrt(2 / mp.pi)) / 8
emit(
    five_site_factor=factor,
    five_site_energy=K * factor,
    archived_K=mp.mpf("1.938689655050537") / factor,
)

cases = deck.pop("cases")
for name, case in cases.items():
    q = deck["charges"]
    eta = [deck["widths"][i] for i in case["types"]]
    diagonal = (
        K * sum(q[i] ** 2 * e for i, e in enumerate(eta) if e > 0) / mp.sqrt(2 * mp.pi)
    )
    d = case.get("d", [0, 0, 0])
    r = mp.norm(d)
    energy = 0
    force = [0, 0, 0]
    if 0 < r < deck["cutoff"]:
        variance = sum(mp.mpf(e) ** -2 for e in eta if e > 0)
        a = 1 / mp.sqrt(variance) if variance else mp.inf
        C = K * q[0] * q[1]
        energy = C * mp.erf(a * r) / r
        x = a * r
        term = 2 * x * mp.exp(-x * x) / mp.sqrt(mp.pi) if variance else 0
        radial = C * (mp.erf(x) - term) / r**2
        derivative = mp.diff(lambda s, C=C, a=a: C * mp.erf(a * s) / s, r)
        if not mp.almosteq(radial, -derivative, rel_eps=mp.mpf("1e-60")):
            raise ArithmeticError(name)
        force = [radial * t / r for t in d]
    stress = [
        d[i] * force[j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    ]
    emit(
        name=name,
        **deck,
        **case,
        off=energy,
        diagonal=diagonal,
        on=energy + diagonal,
        force0=force,
        stress=stress,
    )
