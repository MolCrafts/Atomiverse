"""Compare two slab wave packets against full molecular dynamics (Python 3.10+)."""

import argparse
import cmath
import math
import subprocess
import tempfile
from pathlib import Path

DT = 0.08
# nz, frames, mass, then (atoms, bonds, nodes, overlap atoms) for MD and coupled runs.
PACKETS = {
    "P": (4, 601, 3328, (3344, 30016, 0, 0), (1936, 17344, 212, 272)),
    "X": (10, 1401, 10880, (10920, 98080, 0, 0), (6120, 54880, 690, 680)),
}


def integral(values):
    return DT * (math.fsum(values[1:-1]) + 0.5 * (values[0] + values[-1]))


def read_trace(path, packet, model):
    nz, frames, mass, md_size, coupled_size = PACKETS[packet]
    coupled = model != "md"
    size = coupled_size if coupled else md_size
    with path.open(encoding="ascii") as stream:
        if stream.readline().split() != ["ATV-SLAB-1", packet, model, "4", str(nz), *map(str, size), str(frames)]:
            raise ValueError(f"{path}: unexpected slab header")
        rows = [list(map(float, line.split())) for line in stream]
    if len(rows) != frames:
        raise ValueError(f"{path}: expected {frames} frames, got {len(rows)}")
    sites = 4 * nz
    for step, row in enumerate(rows):
        if len(row) != 18 + 12 * sites + 3 * (sites // 4) or not all(map(math.isfinite, row)):
            raise ValueError(f"{path}: invalid frame {step}")
        if row[:2] != [step, DT] or row[13] != (step + 1 if coupled else 0) or abs(row[14] - mass) >= 1e-9:
            raise ValueError(f"{path}: clock, projection count or mass at step {step}")
        # Each sampled site has mass at least one. Its kinetic energy is part of the total.
        if math.hypot(*row[18 + 6 * sites :]) > math.sqrt(2 * (row[4] + row[6])) * (1 + 1e-10):
            raise ValueError(f"{path}: velocities exceed the kinetic energy at step {step}")
        residuals = [row[2], *row[9:13], math.hypot(*row[15:18]), abs(row[7] + row[8])]
        if min(residuals) < 0 or max(residuals) >= 1e-9 or (not coupled and any(row[5:14])):
            raise ValueError(f"{path}: force, constraint, momentum or power at step {step}")

    energy = [sum(row[3:7]) for row in rows]
    # A^2/2 times the squared envelope (sum of cos^8) and mean squared carrier.
    initial = 0.5e-8 * sites * 40 * (35 / 128) * 0.5
    if abs(energy[0] / initial - 1) >= 1e-10 or any(min(row[3:7]) < 0 for row in rows):
        raise ValueError(f"{path}: invalid energy")
    drift = max(abs(e / energy[0] - 1) for e in energy)
    if drift >= 0.01:
        raise ValueError(f"{path}: energy drift exceeds limit")
    if not coupled:
        return rows, drift, None

    solid = [row[5] + row[6] for row in rows]
    power = [row[8] for row in rows]
    work = abs(integral(power) - (solid[-1] - solid[0])) / energy[0]
    if max(map(abs, power)) <= 1e-12 or max(solid) <= 0.01 * energy[0] or not work < 0.01:
        raise ValueError(f"{path}: inactive coupling or unbalanced solid work")
    return rows, drift, work


def channels(row, nz):
    """Force on the left atom and mean velocity, component by component across the cut."""
    velocity = 2 * 4 * nz * 3  # Two planes of displacement precede the velocities.
    for y in range(4):
        for z in range(nz):
            i = 18 + 3 * (y * nz + z)
            for dy, dz in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                j = 18 + 3 * ((4 + (y + dy) % 4) * nz + (z + dz) % nz)
                bond = (1 + (row[j] - row[i]), dy + (row[j + 1] - row[i + 1]), dz + (row[j + 2] - row[i + 2]))
                stretch = 1 - math.hypot(1, dy, dz) / math.hypot(*bond)
                for k, length in enumerate(bond):
                    yield stretch * length, 0.5 * (row[velocity + i + k] + row[velocity + j + k])


def echo(md, trial, nz):
    """Signed reflected fraction from the flux of the difference wave."""
    incident, reflected = [], []
    for ref, test in zip(md, trial, strict=True):
        forward = back = 0.0
        for (f, v), (g, w) in zip(channels(ref, nz), channels(test, nz), strict=True):
            forward -= f * v
            back += (g - f) * (w - v)
        incident.append(forward)
        reflected.append(back)
    incoming = integral(incident)
    if not math.isfinite(incoming) or incoming <= 0.05 * sum(md[0][3:7]):
        raise ValueError("weak or reversed incident wave")
    return integral(reflected) / incoming


def receiver(rows, nz):
    signal = [value for row in rows for value in row[18 + 12 * 4 * nz :]]
    if math.hypot(*signal) <= 1e-9:
        raise ValueError("empty receiver")
    if nz == 10 and math.hypot(*signal[1::3]) <= math.hypot(*signal[::3], *signal[2::3]):
        raise ValueError("expected a y-polarized shear wave")
    return signal


def phase(md, trial):
    """X phase in degrees at kz = pi/5, sampled at even y and z."""
    kernel = [cmath.exp(-1j * math.pi * z / 5) for z in range(0, 10, 2)] * 2

    def project(signal):
        mode = [
            sum(weight * signal[t + 3 * j + k] for j, weight in enumerate(kernel))
            for t in range(0, len(signal), 3 * len(kernel))
            for k in range(3)
        ]
        norm = math.hypot(*map(abs, mode))
        if norm <= 1e-12 * math.hypot(*signal):
            raise ValueError("missing X mode")
        return mode, norm

    a, norm_a = project(md)
    b, norm_b = project(trial)
    cross = sum(x.conjugate() * y for x, y in zip(a, b, strict=True))
    if abs(cross) <= 1e-12 * norm_a * norm_b:
        raise ValueError("undefined X phase")
    return math.degrees(cmath.phase(cross))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="path to projected-slab")
    parser.add_argument("packet", nargs="?", choices=PACKETS, help="run one packet (default: both)")
    args = parser.parse_args()
    print("packet model receiver_% echo_% phase_deg drift_% work_%")
    with tempfile.TemporaryDirectory() as directory:
        for packet in [args.packet] if args.packet else PACKETS:
            nz = PACKETS[packet][0]
            for model in ("md", "linear", "profile", "angular"):
                path = Path(directory) / f"{packet}-{model}.txt"
                subprocess.run([args.executable.resolve(), packet, model, path], check=True, stdout=subprocess.DEVNULL)
                rows, drift, work = read_trace(path, packet, model)
                signal = receiver(rows, nz)
                if model == "md":
                    md, reference = rows, signal
                error = math.dist(signal, reference) / math.hypot(*reference)
                reflection = echo(md, rows, nz)
                angle = phase(reference, signal) if packet == "X" else None
                values = [100 * error, 100 * reflection, angle, 100 * drift, None if work is None else 100 * work]
                if not all(math.isfinite(v) for v in values if v is not None):
                    raise ValueError(f"{path}: nonfinite comparison")
                print(packet, model, *("n/a" if v is None else f"{v:.10f}" for v in values))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ArithmeticError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
