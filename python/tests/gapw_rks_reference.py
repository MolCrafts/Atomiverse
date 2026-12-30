"""External reference energies and occupied levels for periodic GAPW."""

# CP2K 2026.2, ENERGY| Total FORCE_EVAL and MO| Eigenvalue [a.u.], in Ha.
# Periodic Gamma GAPW PBE DZVP-ALL/ALL, neutral singlet, FORCE_PAW, ORB,
# GC_SIMPLE 160, Lebedev 302, LMAXN0 2, four grids 600/60 Ry, PW XC gradient,
# EPS_DEFAULT/FIT/ISO/RHO0 1e-12/1e-6/1e-12/1e-10, atomic guess, standard
# diagonalization, Broyden 0.3, EPS_SCF 1e-8, EPS_EIGVAL 1e-8, all states.
# Compact unit case with the same settings. Water in a 4 A cube at
# O(2,2,2) H(1.98,2.78,1.42) H(1.89,1.26,1.38).
WATER_4A = (
    -76.33651430127036,
    [-18.673253849585, -0.841890373896, -0.390048928532, -0.251893503669, -0.170107773621],
)

# Larger validation cells for offline solves.
# Water in a 10 A cube, O(5.05,5.02,5.11) H(5.03,5.80,4.53) H(4.94,4.28,4.49).
# Diamond in a 3.567 A cube, FCC sites plus (1/4,1/4,1/4) in fractional units.
# Each entry gives the system, total, occupied energies and Tr(PS).
PINS = [
    [
        "water",
        -76.3611246172168,
        [-18.758316226256, -0.914179851118, -0.466366473059, -0.326465397806, -0.247190165492],
        10,
    ],
    [
        "diamond",
        -304.00839675411146,
        [
            -9.285142126255,
            -9.284952261431,
            -9.284952261423,
            -9.284952261423,
            -9.284952260842,
            -9.284952260841,
            -9.28495226084,
            -9.284707897314,
            -0.31820633427,
            0.003796993644,
            0.003796993645,
            0.003796993645,
            0.003796993655,
            0.003796993655,
            0.003796993655,
            0.242475527703,
            0.242475527703,
            0.242475527704,
            0.242475527705,
            0.242475527705,
            0.242475527705,
            0.476914262497,
            0.476914262497,
            0.476914262504,
        ],
        48,
    ],
]
