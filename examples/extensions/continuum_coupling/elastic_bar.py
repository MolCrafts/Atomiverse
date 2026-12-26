"""One fixed-free bar element coupled to a two-atom chain in LJ units."""
import math
import subprocess
import sys


def check(ok):
    if not ok:
        raise ValueError("unexpected chain response or balance error")


def coupled(exe, dt):
    steps = round(4 / dt)
    x, v = [0., 0., 0.], [.1, 0., 0.]
    face = velocity = work = drift = 0.
    with subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as md:
        print("ATV-FEA-COUPLING 1 lj 1", 2, steps, dt, .1, 0, file=md.stdin)
        for step in range(steps + 1):
            print(face, file=md.stdin, flush=True)
            if not step:
                check(md.stdout.readline().split() == ["ATV-FEA-COUPLING-READY", "1", "lj", "1"])
            index, force, a, va, b, vb = map(float, md.stdout.readline().split())
            check(index == step and abs(force - (b - face)) < 1e-12)
            acc = 2 * (force - face)
            if step:
                velocity += dt * acc / 2
                work += (prev + force) * (face - last_face - b + last_b) / 2
            check(abs(work + force**2 / 2) < 1e-12)
            energy = (va**2 + velocity**2)/4 + (vb**2 + (b-a)**2 + force**2 + face**2)/2
            drift = max(drift, abs(energy - .0025))
            error = [a-x[0], b-x[1], face-x[2], va-v[0], vb-v[1], velocity-v[2]]
            check(all(math.isfinite(e) and abs(e) < 1e-10 for e in error))
            prev, last_face, last_b = force, face, b
            velocity += dt * acc / 2
            face += dt * velocity
            # Independent monolithic mass-lumped system, including the clamp.
            for half in range(2):
                p, q, r = x
                f = (2*(q-p), p-2*q+r, 2*(q-2*r))
                v = [u + dt*g/2 for u, g in zip(v, f)]
                if not half:
                    x = [y + dt*u for y, u in zip(x, v)]
        check(md.wait(timeout=3) == 0)
    return drift


if __name__ == "__main__":
    exe = sys.argv[1]
    coarse, fine = (coupled(exe, h) for h in (.04, .02))
    check(3.8 < coarse/fine < 4.2 and fine < 2e-6)
    for bad in ("bad 1 lj 1", "ATV-FEA-COUPLING 1 lj 1 2 1 .1 0 0 0"):
        check(subprocess.run([exe], input=bad, text=True, timeout=3).returncode == 1)
    print("peak energy errors", coarse, fine)
