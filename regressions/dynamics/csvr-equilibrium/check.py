"""Check force-free ramp moments, with optional paired FP64 CUDA output."""

import argparse

import numpy as np


def check(path):
    rows = np.loadtxt(path)
    if rows.shape != (2048, 6) or not np.isfinite(rows).all():
        raise ValueError("incomplete or nonfinite ramp")
    c = np.exp(-0.2)
    for group, dof in enumerate((45, 21)):
        for cooling in (0, 1):
            data = rows[(rows[:, 0] == group) & (rows[:, 1] == cooling)]
            np.testing.assert_array_equal(data[:, 2], np.arange(50001, 50513))
            mean = data[0, 3]
            np.testing.assert_allclose(data[:, 3], mean, rtol=1e-9, atol=0)
            variance = 0.0
            for step in range(17):
                target = 0.5 + 1.5 * ((16 - step) if cooling else step) / 16
                q = (1 - c) * target / 2
                variance = c * c * variance + 4 * c * q * mean + 2 * dof * q * q
                mean = c * mean + dof * q
                if step not in (7, 16):
                    continue
                blocks = data[:, 4 if step == 7 else 5].reshape(64, 8)
                for values, expected in (
                    (blocks.mean(1), mean),
                    (blocks.var(1, ddof=1), variance),
                ):
                    se = values.std(ddof=1) / 8
                    print(path, group, cooling, step + 1, values.mean(), expected, se)
                    if not (se > 0 and abs(values.mean() - expected) <= 5 * se):
                        raise ValueError("ramp outside five standard errors")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu")
    parser.add_argument("cuda", nargs="?")
    args = parser.parse_args()
    cpu = check(args.cpu)
    if args.cuda:
        gpu = check(args.cuda)
        np.testing.assert_allclose(gpu, cpu, rtol=1e-9, atol=0)
        print("maximum relative K error", np.max(np.abs(gpu[:, 3:] / cpu[:, 3:] - 1)))
