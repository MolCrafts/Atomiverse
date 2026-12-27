"""Analytic pivot deck and five-standard-error bounds. See REFERENCE.md."""

import json
import math
import platform

samples = 20_000
p = math.sqrt(math.pi / 8) * math.erf(math.sqrt(2))
targets = {}
for name, mean, variance in (
    ("first", 0, 1 / 3),
    ("second", 1 / 3, 4 / 45),
    ("fourth", 1 / 5, 16 / 225),
    ("cross", 0, 1 / 15),
    ("accept", p, p * (1 - p)),
):
    se = math.sqrt(variance / samples)
    targets[name] = dict(mean=mean, se=se, tolerance=5 * se)

print(
    json.dumps(
        dict(
            python=platform.python_version(),
            units="metal",
            temperature_K=300,
            K_eV=300 * 1.380649e-23 / 1.602176634e-19,
            bond_K_eV_per_A2=1.0,
            bond_length_A=3.0,
            box_A=10.0,
            max_angle_rad=math.pi,
            tags=[77, 42, 18, 7, 94, 25],
            xyz_A=[
                [6, 5, 5],
                [9, 5, 5],
                [12, 5, 5],
                [12, 8, 5],
                [12, 5, 8],
                [15, 5, 5],
            ],
            bonds=[[0, 1], [1, 2], [2, 3], [2, 4], [2, 5]],
            angle=[0, 1, 2],
            path=[42, 18],
            orders=[[3, 2, 5, 0, 4, 1], [4, 0, 1, 5, 2, 3]],
            samples=samples,
            seeds={"geometry": [100001, 120000], "accept": [200001, 220000]},
            geometry_atol=1e-10,
            energy_atol_eV=1e-12,
            identity_atol=1e-12,
            targets=targets,
        ),
        sort_keys=True,
    )
)
