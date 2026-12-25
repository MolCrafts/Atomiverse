"""Pin derivation for regressions/md/electric-fields.

Literature oracle (no MetalWalls binary installed; mainline LAMMPS has no
constant-D ensemble):

- Zhang & Sprik, Phys. Rev. B 93, 144201 (2016): constant-D electric
  enthalpy F = E_PBC + V (D - 4 pi P)^2 / (8 pi), field E = D - 4 pi P.
- Cox & Sprik, J. Chem. Phys. 151, 064506 (2019): finite-field bulk
  electrolyte formalism with itinerant polarization.

Unit system: eV / Angstrom / e / fs / amu with
  k_e = 1/(4 pi eps0) = 14.399645 eV*Angstrom/e^2   (units::coulomb)
  force_to_accel = 1/103.6427                        (units::force_to_accel)
so 4*pi*k_e converts P [e/A^2] into a field [V/A] and
U_D = V * E_z^2 / (8*pi*k_e) is in eV.

Run: python3 constant_d_pins.py
"""

import platform
from math import acos, cos, floor, pi, sin, sqrt

K_E = 14.399645
FOUR_PI_K = 4.0 * pi * K_E
F2A = 1.0 / 103.6427

# Geometry shared by all gates: +-1 e pair on z in cubic L=10 (V=1000).
V = 1000.0
D_SEP = 2.0  # [A]

print("== Gate A: static, D_z = 0.5 V/A ==")
Pz = 1.0 * D_SEP / V
Dz = 0.5
Ez = Dz - FOUR_PI_K * Pz
U = V * Ez * Ez / (8.0 * pi * K_E)
print(f"P_z      = {Pz:.16e} e/A^2")
print(f"E_z      = {Ez:.16e} V/A")
print(f"U_D      = {U:.16e} eV")
print(f"F_z(+q)  = {Ez:.16e} eV/A")

print("== Gate B: dynamics, D_z = 0 (plasma-like oscillation) ==")
mu = 0.5  # reduced mass of two 1-amu particles [amu]
dk = FOUR_PI_K * 1.0 / V  # harmonic constant on relative coord d [eV/A^2]
omega = sqrt(dk / mu * F2A)
U0 = 2.0 * pi * K_E * D_SEP * D_SEP / V
print(f"omega    = {omega:.16e} 1/fs   (period {2 * pi / omega:.6f} fs)")
print(f"U0       = {U0:.16e} eV")
dt = 0.1
for nstep in (266, 532):
    t = nstep * dt
    print(f"d({t:5.1f} fs) = {D_SEP * cos(omega * t):.16e} A  (continuous)")
# velocity-Verlet discrete twin (frequency acos(1 - w^2 dt^2/2)/dt) to
# justify the 5e-5 A regression tolerance:
wtil = acos(1.0 - omega * omega * dt * dt / 2.0) / dt
for nstep in (266, 532):
    t = nstep * dt
    d_vv = D_SEP * cos(wtil * t)
    d_ct = D_SEP * cos(omega * t)
    print(f"VV-discrete d(step {nstep}) = {d_vv:.16e}  (diff {d_vv - d_ct:+.3e})")

# Orthorhombic crossing pins. Use SI definitions independently of the
# historical rounded eV/fs constants above. One record per final state.
elementary_charge = 1.602176634e-19
avogadro = 6.02214076e23
lengths = (10, 12, 14)
volume = 10 * 12 * 14
start_plus = (19.7, -11.7, 13.7)
start_minus = (0.3, 11.7, 0.3)
source = f"PRB93-144201+JCP151-064506/Python-{platform.python_version()}"

for style, dt, joule, second in (
    ("lj", 0.02, 1, 1),
    ("real", 0.2, 4184 / avogadro, 1e-15),
    ("metal", 0.0002, elementary_charge, 1e-12),
):
    if style == "lj":
        k = qe2f = impulse = 1
    else:
        k = 8.9875517923e9 * elementary_charge**2 / (joule * 1e-10)
        qe2f = elementary_charge / joule
        impulse = joule * second**2 / ((1e-3 / avogadro) * 1e-20)
    for mode in ("vacuum", "feedback", "zero", "additive"):
        dx, dy = 0.125 * qe2f, -0.25 * qe2f
        dz = 0 if mode == "zero" else 0.375 * qe2f
        extra = 0.0625 * qe2f if mode == "additive" else 0
        for n in (1, 2, 7):
            # Unit masses and charges. The initial relative drift per step
            # is 0.38 along +x,-y,+z. The centre drifts by 0.01.
            separation, centre = [], []
            for axis, field in enumerate((dx + extra, dy, dz)):
                sign = -1 if axis == 1 else 1
                a, b = start_plus[axis], start_minus[axis]
                centre.append((a + b) / 2 + sign * 0.01 * n)
                if axis == 2 and mode != "vacuum":
                    spring = 4 * pi * k / volume
                    equilibrium = dz / spring
                    theta = acos(1 - spring * impulse * dt**2)
                    s = equilibrium + (a - b - equilibrium) * cos(n * theta)
                    s += 0.38 * sin(n * theta) / sin(theta)
                else:
                    s = a - b + sign * 0.38 * n + field * impulse * (n * dt) ** 2
                separation.append(s)
            mx, my, mz = separation
            polarization = [m / volume for m in separation]
            ez = dz
            energy = -dx * mx - dy * my
            if mode == "vacuum":
                energy -= dz * mz
            else:
                ez -= 4 * pi * k * polarization[2]
                energy += volume * ez**2 / (8 * pi * k)
            images = [
                floor((c + sign * s / 2) / length)
                for sign in (1, -1)
                for c, s, length in zip(centre, separation, lengths)
            ]
            print(
                source,
                style,
                mode,
                n,
                energy - extra * mx,
                energy,
                ez / qe2f,
                polarization[2],
                *polarization,
                *separation,
                dx + extra,
                dy,
                ez,
                *images,
            )
