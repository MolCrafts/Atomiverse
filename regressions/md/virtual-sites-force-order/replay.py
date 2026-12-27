"""Check the public MD result against LAMMPS and virtual work."""

import argparse
import json
import os
from pathlib import Path

import molpy
import numpy as np
from atomiverse.md import (
    MD,
    FixEfield,
    FixShake,
    FixRattle,
    FixWallLJ93,
    FixWallLJ126,
    VirtualSites,
)
from atomiverse.md.integrator import VelocityVerlet

VOIGT = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])
FIELD = np.array([0.2, -0.1, 0.05])
DX = 0.9572 * np.cos(np.deg2rad(104.52 / 2))
ALPHA = 0.15 / DX
PINS = list(
    map(json.loads, Path(__file__).with_name("pins.jsonl").read_text().splitlines())
)
WATER = np.array(PINS[0]["xyz"]).reshape(3, 3)


def check(actual, expected, rtol=1e-8):
    expected = np.asarray(expected)
    error = np.abs(np.asarray(actual) - expected)
    assert np.all(error <= np.where(expected == 0, 1e-12, rtol * np.abs(expected))), (
        actual,
        expected,
    )


def parent_forces(raw, u, v, a, c):
    m = raw[3]
    h1 = a * m + c * np.cross(v, m)
    h2 = a * m + c * np.cross(m, u)
    return raw[:3] + np.stack([m - h1 - h2, h1, h2])


def run(device, wall=None, field=False, constraint=None, direct=False, cross=False):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(32.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    rows = np.array([2, 3, 0, 1])
    atoms.insert("tag", (rows + 1).astype(np.int32))
    atoms.insert("mass", np.array([15.9994, 1.008, 1.008, 0])[rows])
    atoms.insert("type_id", np.zeros(4, dtype=np.uint64))
    q = np.array([0, 0.52, 0.52, -1.04])
    if direct:
        q = np.r_[PINS[0]["forces"][::3], 0.0] / FIELD[0]
    atoms.insert("charge", q[rows])
    for axis, coord in zip("xyz", np.vstack([WATER, [1.0, 1.0, 1.0]]).T, strict=True):
        atoms.insert(axis, coord[rows])
    frame["atoms"] = atoms
    sim = MD(device=device, units="metal")
    sim.set_integrator(VelocityVerlet(0.0001))
    if device == "cuda":
        # A pressure consumer requests all six virial components.
        sim.set_pressure_series(os.devnull, 1, 1.0, 0)
    if constraint:
        bonds = molpy.Block()
        for key, values in (("atomi", [2, 2]), ("atomj", [3, 0]), ("type_id", [0, 0])):
            bonds.insert(key, np.array(values, dtype=np.uint32))
        frame["bonds"] = bonds
        fix = constraint(0.0001, tolerance=1e-12)
        fix.constrain_bond(0, 0.9572)
        sim.set_observer(fix)
    sites = VirtualSites(device=device)
    if cross:
        sites.add_out_of_plane3(4, 1, 2, 3, 0.1, 0.1, -0.3)
    else:
        sites.add_weighted3(
            4, 1, 2, 3, sites.tip4p_alpha(0.15, 0.9572, np.deg2rad(104.52))
        )
    sim.set_observer(sites)
    if field:
        sim.on("post_force").add(FixEfield(*FIELD))
    if wall:
        face, *args = wall["walls"].split()
        cls = {"lj93": FixWallLJ93, "lj126": FixWallLJ126}[wall["style"]]
        axis = "xyz".index(face[0])
        side = -1 if face.endswith("lo") else 1
        plane, eps, sigma, cutoff = map(float, args)
        surface = cls(axis, side, plane, eps, sigma, cutoff, device=device)
        sim.set_observer(surface)
    snapshots = []
    for steps in (0, 1):
        sim.run(frame, steps)
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        xyz, velocity, force = (
            np.column_stack([atoms[prefix + k] for k in "xyz"])[order]
            for prefix in ("", "v", "f")
        )
        np.testing.assert_array_equal(force[3], 0.0)
        energy = frame.meta["energy"]
        reaction = surface.last_reaction if wall else 0.0
        if not constraint:
            u, v = xyz[1:3] - xyz[0]
            a, c = (0.1, -0.3) if cross else (ALPHA / 2, 0.0)
            check(xyz[3], xyz[0] + a * (u + v) + c * np.cross(u, v))
            raw = q[:, None] * FIELD if field else np.zeros_like(force)
            pe = -np.sum(raw * xyz)
            total = np.zeros(3)
            virial = np.zeros((3, 3))
            if wall:
                d = side * (plane - xyz[:, axis])
                assert np.all((d > 0) & (d < cutoff))
                p, r, scale, coeff = (
                    (9, 3, eps, 2 / 15)
                    if wall["style"] == "lj93"
                    else (12, 6, 4 * eps, 1)
                )
                rep = coeff * (sigma / d) ** p
                attr = (sigma / d) ** r
                shift = coeff * (sigma / cutoff) ** p - (sigma / cutoff) ** r
                load = -side * scale * (p * rep - r * attr) / d
                value = scale * np.sum(rep - attr - shift)
                virial[axis, axis] = -side * np.dot(d, load)
                if steps == 0:
                    check(virial[VOIGT], wall["virial"])
                    check(load, np.array(wall["forces"]).reshape(4, 3)[:, axis])
                    check(value, wall["pe"])
                    check(reaction, wall["reaction"][0])
                raw[:, axis] += load
                pe += value
                check(reaction, -load.sum())
                total[axis] = -reaction
            check(force.sum(axis=0), total)
            check(energy, pe)
            m = raw[3]
            n = np.cross(u, v)
            virial += c * (np.dot(n, m) * np.eye(3) - np.outer(n, m) - np.outer(m, n))
            check(frame.meta["stress"], virial[VOIGT])
            check(force[:3], parent_forces(raw, u, v, a, c))
            # Compare the residual against zero, including symmetry cancellations.
            check(np.cross(xyz - xyz[0], force - raw).sum(axis=0), np.zeros(3))
        torque = np.cross(xyz - xyz[0], force).sum(axis=0)
        snapshots.append(
            dict(
                xyz=xyz,
                velocity=velocity,
                force=force,
                energy=energy,
                reaction=reaction,
                torque=torque,
                stress=np.asarray(frame.meta["stress"]),
            )
        )
    return snapshots


def replay(cuda):
    pin = PINS[0]
    check(pin["off"], np.zeros(9))
    field_forces = np.array(pin["forces"]).reshape(3, 3)
    cases = [(None, True, False), (None, True, True)]
    cases.extend(
        (wall, field, wall["case"] == "cross")
        for wall in PINS[1:]
        for field in (False, True)
    )
    for wall, field, cross in cases:
        # The TIP4P field pin applies only to the weighted site.
        has_wall_pin = wall and (not field or not cross)
        if has_wall_pin:
            raw = np.array(wall["forces"]).reshape(4, 3)
            u, v = WATER[1:] - WATER[0]
            a, c = (0.1, -0.3) if cross else (ALPHA / 2, 0.0)
            pinned_force = parent_forces(raw, u, v, a, c)
            pinned_energy = wall["pe"]
            if field:
                pinned_force += field_forces
                pinned_energy += pin["pe"]
        for device in ("cpu", "cuda") if cuda else ("cpu",):
            snapshots = run(device, wall, field, cross=cross)
            if has_wall_pin:
                check(snapshots[0]["force"][:3], pinned_force)
                check(snapshots[0]["energy"], pinned_energy)
            elif not wall and not cross:
                for state in snapshots:
                    check(state["force"][:3], field_forces)
                check(snapshots[0]["energy"], pin["pe"])
                check(
                    snapshots[0]["torque"],
                    2 * 0.52 * (DX - 0.15) * np.array([0, -FIELD[2], FIELD[1]]),
                )
            if device == "cpu":
                host = snapshots
            for step, (state, ref) in enumerate(zip(snapshots, host, strict=True)):
                for key in ("xyz", "velocity", "force", "energy", "reaction", "stress"):
                    expected = np.copy(ref[key])
                    if cross and not field:
                        # Reflection in y swaps H1/H2 and fixes O. A z wall
                        # leaves O's y force/velocity and the yz moment zero.
                        if key in ("force", "velocity"):
                            expected[0, 1] = 0
                        elif key == "stress":
                            expected[5] = 0
                    check(state[key], expected, 1e-9)
                print(
                    json.dumps(
                        dict(
                            device=device,
                            step=step,
                            field=field,
                            cross=cross,
                            wall=wall and wall["style"] + " " + wall["walls"],
                            **state,
                        ),
                        default=lambda x: x.tolist(),
                        allow_nan=False,
                    ),
                    flush=True,
                )
    for cls in (FixShake, FixRattle):
        for device in ("cpu", "cuda") if cuda else ("cpu",):
            for state, direct in zip(
                run(device, field=True, constraint=cls),
                run(device, field=True, constraint=cls, direct=True),
                strict=True,
            ):
                check(state["force"], direct["force"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cuda", action="store_true", help="also check FP64 CUDA against CPU"
    )
    replay(parser.parse_args().cuda)
    print("LAMMPS 20250722 field, constraints, walls and combined loads passed")
