"""Reed, Lanning & Madden, JCP 126, 084704 (2007), DOI 10.1063/1.2464084.
MetalWalls, JOSS 5, 2373 (2020), eq. 6. Scalar two-site minima in metal units.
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
    "citation": __doc__.strip(),
    "units": "angstrom, e, eV, V",
    "metal_K": K,
}


def pin(case, step):
    mode = case["id"]
    u, v = case["eta"]
    p, s = case["psi"]
    ion = deck["ion_charge"]
    sites = [list(r) for r in deck["sites"]]
    sites[2][0] += step * deck["dx_per_step"]
    if mode == "split":
        sites[2][2] = case["ion_z"]

    def kernel(i, j, width):
        delta = [x - y for x, y in zip(sites[i], sites[j], strict=True)]
        r = mp.norm(delta)
        t = width * r
        phi = K * mp.erf(t) / r
        grad = (phi - 2 * K * width * mp.exp(-(t**2)) / mp.sqrt(mp.pi)) / r**2
        return phi, [grad * x for x in delta], delta

    a, d = [K * w * mp.sqrt(2 / mp.pi) for w in (u, v)]
    cross = kernel(0, 1, u * v / mp.sqrt(u**2 + v**2))
    left, right = kernel(0, 2, u), kernel(1, 2, v)
    c = cross[0]
    b, e = left[0] * ion, right[0] * ion
    h, g = p - b, s - e
    target = -ion if mode == "global" else 0
    shift = 0
    if mode in ("neutral", "global"):
        x = (h - g + (d - c) * target) / (a + d - 2 * c)
        y = target - x
        shift = a * x + c * y - h
    elif mode == "free":
        det = a * d - c**2
        x, y = (d * h - c * g) / det, (a * g - c * h) / det
    elif mode == "mixed":
        y = case["charges"][1]
        x = (h - c * y) / a
    elif mode == "split":
        x = y = case["charges"][0] / 2
    else:
        assert mode == "conq"
        x, y = case["charges"]
    psi1 = p if mode not in ("conq", "split") else a * x + c * y + b
    psi2 = s if mode in ("free", "neutral", "global") else c * x + d * y + e
    work = -p * x - s * y
    pair = (a * x**2 + d * y**2) / 2 + c * x * y + b * x + e * y
    forces = [[0] * 3 for _ in sites]
    electrode = [[0] * 3 for _ in sites]
    stress = [0] * 6
    for i, j, term, qq in [
        (0, 2, left, x * ion),
        (1, 2, right, y * ion),
        (0, 1, cross, x * y),
    ]:
        _, field, delta = term
        for k in range(3):
            forces[i][k] += qq * field[k]
            forces[j][k] -= qq * field[k]
            if j == 2:
                electrode[i][k] = qq * field[k]
        for k, (l, r) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
            stress[k] += qq * delta[l] * field[r]
    return {
        "id": mode,
        "step": step,
        "sites": sites,
        "eta": [u, v],
        "applied": [p, s],
        "prescribed": case.get("charges", []),
        "charges": [x, y, ion],
        "psi": [psi1, psi2],
        "delta": psi2 - psi1,
        "target": target,
        "shift": shift,
        "raw_neutrality": abs(x + y),
        "pair": pair,
        "work": work,
        "total": pair + work,
        "forces": forces,
        "electrode": electrode,
        "stress": stress,
        "elastance": [a, c, d],
        "electrolyte": [b, e],
    }


for case in deck["cases"]:
    for step in (0, 2):
        print(json.dumps(source | pin(case, step), default=lambda x: mp.nstr(x, 23)))
