"""Print genuine libxc CAM-B3LYP semilocal energies and first derivatives."""

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyscf
from pyscf.dft import libxc

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--header", type=Path, required=True)
args = parser.parse_args()
points = [
    (0.5, 0.5, [0, 0, 0], [0, 0, 0]),
    (0.3, 0.1, [0.2, 0.1, -0.1], [0.05, -0.02, 0.03]),
    (0.8, 0.2, [1, -0.3, 0.2], [-0.2, 0.1, 0.02]),
    (1e-4, 1e-5, [0.003, 0.001, -0.002], [0.0002, -0.0001, 0.0003]),
    (1e-8, 1e-8, [0, 0, 0], [0, 0, 0]),
    (3e-5, 3e-5, [0, 0, 0], [0, 0, 0]),
    (3.2e-5, 3.2e-5, [0, 0, 0], [0, 0, 0]),
    (0.4, 0, [0.2, -0.1, 0.05], [0, 0, 0]),
    (0, 0.4, [0, 0, 0], [0.2, -0.1, 0.05]),
    (0.5, 1e-8, [0.1, 0.05, -0.07], [1e-9, -1e-9, 2e-9]),
    (0.1, 0.2, [0.3, -0.2, 0.1], [-0.3, 0.2, -0.1]),
    (1e-6, 1e-8, [0.01, 0.02, 0.03], [-0.001, 0.002, -0.003]),
    (0.05, 0.03, [10, 20, 30], [3, -4, 2]),
    (10, 5, [1, -2, 3], [0.3, 0.1, -0.2]),
    (0.03, 0.04, [1e-8, 0, 0], [-1e-8, 0, 0]),
]
# Keep the original grid and one-spin ITYH probes in their original order.
original = points.copy()
for ra, rb, ga, gb in (original[7], original[9]):
    for direction in (0.0, np.inf):
        points.append((float(np.nextafter(ra, direction)), rb, ga, gb))
        if rb > 0 or direction > 0:
            points.append((ra, float(np.nextafter(rb, direction)), ga, gb))
# A dilute majority makes the LYP spin floor visible above the absolute gate.
points.append((1e-4, 0, [0.003, 0, 0], [0, 0, 0]))
for boundary in (1e-15, 1e-14, 5e-13, 0.5e-6):
    for factor in (0.1, 0.99, 1.0, 1.01, 10.0):
        rb = boundary * factor
        for gb in ([0, 0, 0], [0.1 * rb, -0.1 * rb, 0.2 * rb]):
            point = (0.5, rb, original[9][2], gb)
            if point not in points:
                points.append(point)
for ra, rb, ga, gb in [original[9], *points[len(original) :]]:
    points.append((rb, ra, gb, ga))

rho = np.ascontiguousarray(
    np.array([[[ra, *ga], [rb, *gb]] for ra, rb, ga, gb in points]).transpose(1, 2, 0)
)
records = [
    {
        "input": [
            ra,
            rb,
            float(np.dot(ga, ga)),
            float(np.dot(ga, gb)),
            float(np.dot(gb, gb)),
        ],
        "gradients": [ga, gb],
        "components": {},
    }
    for ra, rb, ga, gb in points
]
components = ("GGA_X_B88", "GGA_X_ITYH", "LDA_C_VWN", "GGA_C_LYP")
for name in ("CAM-B3LYP", *components):
    ingredients = rho[:, 0, :].copy() if name == "LDA_C_VWN" else rho
    kwargs = {"omega": 0.33} if name == "GGA_X_ITYH" else {}
    exc, vxc, _, _ = libxc.eval_xc(name, ingredients, spin=1, deriv=1, **kwargs)
    for i, record in enumerate(records):
        sigma = [0.0] * 3 if name == "LDA_C_VWN" else vxc[1][i].tolist()
        values = [float(exc[i] * sum(record["input"][:2])), *vxc[0][i].tolist(), *sigma]
        if name == "CAM-B3LYP":
            record["output"] = values
        else:
            record["components"][name] = values
# Recover the original one-spin probes by spin scaling in a single call.
spins = np.ascontiguousarray(
    rho[:, :, : len(original)].transpose(2, 0, 1).reshape(-1, 4).T
)
exc, vxc, _, _ = libxc.eval_xc("GGA_X_ITYH", 2 * spins, spin=0, deriv=1, omega=0.33)
short_range = [
    {
        "input": [float(density), float(np.dot(gradient, gradient))],
        "output": [float(exc[i] * density), float(vxc[0][i]), float(2 * vxc[1][i])],
    }
    for i, (density, *gradient) in enumerate(spins.T)
]
evidence = {
    "utc": datetime.now(UTC).isoformat(),
    "command": sys.argv,
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "pyscf": pyscf.__version__,
    "libxc": libxc.__version__,
    "functional": "CAM-B3LYP (libxc id433)",
    "rsh_coeff": list(libxc.rsh_coeff("CAM-B3LYP")),
    "convention": "energy per volume; derivatives in rho_alpha,rho_beta,sigma_aa,sigma_ab,sigma_bb order; no exact-exchange matrix in local XC",
    "oracle_binaries": {
        str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(pyscf.__file__).resolve().parent.rglob("*.so"))
    },
    "records": records,
    "qualified_domain": "all records, including vacant and minority spins",
    "short_range_component": "GGA_X_ITYH, omega=.33; one-spin values recovered from spin-unpolarized density 2*rho and sigma 4*sigma to avoid zeta cancellation",
    "short_range_records": short_range,
}
args.out.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
header = [
    f"// PySCF {pyscf.__version__}, LibXC {libxc.__version__} via tools/pyscf_oracle/pin_cam_xc.py",
    "// clang-format off",
    "#pragma once",
    "#include <array>",
    "namespace cam_extremes {",
    "using Channels = std::array<double, 6>;",
    "struct Point {",
    "    std::array<double, 5> input;",
    "    Channels cam, b88, ityh, vwn, lyp;",
    "};",
    f"inline constexpr std::array<Point, {len(records)}> points = {{{{",
]
for record in records:
    header.append("    {")
    for values in (record["input"], record["output"], *record["components"].values()):
        header.append("        {" + ", ".join(map(str, values)) + "},")
    header.append("    },")
header += [
    "}};",
    "struct Spin {",
    "    std::array<double, 2> input;",
    "    std::array<double, 3> output;",
    "};",
    f"inline constexpr std::array<Spin, {len(short_range)}> spins = {{{{",
]
for spin in short_range:
    inputs = ", ".join(map(str, spin["input"]))
    outputs = ", ".join(map(str, spin["output"]))
    header.append(f"    {{{{{inputs}}}, {{{outputs}}}}},")
header += ["}};", "} // namespace cam_extremes", "// clang-format on", ""]
args.header.write_text("\n".join(header))
print(
    "pinned",
    len(records),
    "points,",
    len(short_range),
    "ITYH spin samples; PySCF",
    pyscf.__version__,
    "libxc",
    libxc.__version__,
)
