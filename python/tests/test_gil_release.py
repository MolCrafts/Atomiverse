"""Long native calls release the GIL, so other Python threads keep running.

molab runs independent workflow tasks on worker threads. A native call that
holds the GIL for its whole run serialises them: a minimisation beside an AM1
single point would make both wait. Each case makes one native call on a worker
thread while the main thread notes the time again and again. A held GIL stops
the main thread for the whole call, whatever the load of the machine, so it
would have no note from the middle of the call. On a busy machine a short call
can end before the main thread gets a CPU, so the call is made again until
there is such a note.
"""

from __future__ import annotations

import threading
import time

import atomiverse as atv
import molpy
import numpy as np
from _domains import needs

CALLS = 50


def _assert_releases_gil(work) -> None:
    longest = 0.0
    for _ in range(CALLS):
        seconds, seen = _call_beside_main_thread(work)
        if seen:
            return
        longest = max(longest, seconds)
    raise AssertionError(f"no other thread ran during any of {CALLS} calls of up to {longest:.3f} s")


def _call_beside_main_thread(work) -> tuple[float, bool]:
    """How long the call took, and whether the main thread ran in the middle of it."""
    span: list[float] = []
    failure: list[BaseException] = []

    def run() -> None:
        span.append(time.perf_counter())
        try:
            work()
        except BaseException as error:  # surfaced on the main thread
            failure.append(error)
        span.append(time.perf_counter())

    worker = threading.Thread(target=run)
    notes: list[float] = []
    worker.start()
    while worker.is_alive():
        notes.append(time.perf_counter())
        time.sleep(0)
    worker.join()
    if failure:
        raise failure[0]
    start, end = span
    quarter = (end - start) / 4
    return end - start, any(start + quarter < t < end - quarter for t in notes)


def _alkane_frame(n_carbon: int) -> molpy.Frame:
    """All-trans CnH2n+2: tetrahedral angles, 1.53 Å C–C, 1.09 Å C–H."""
    half = np.arccos(-1 / 3) / 2
    dx, dy = 1.53 * np.sin(half), 1.53 * np.cos(half)
    carbon = np.array([[i * dx, (i % 2) * dy, 0.0] for i in range(n_carbon)])
    hydrogen = []
    for i, c in enumerate(carbon):
        side = 1 if i % 2 else -1
        hydrogen.extend(c + 1.09 * np.array([0, side * np.cos(half), z * np.sin(half)]) for z in (-1, 1))
    for end, inner, outward in ((0, 1, -1), (-1, -2, 1)):
        side = np.sign(carbon[inner, 1] - carbon[end, 1])
        hydrogen.append(carbon[end] + 1.09 * np.array([outward * np.sin(half), side * np.cos(half), 0]))
    xyz = np.vstack([carbon, hydrogen])
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, column.copy())
    atoms.insert(
        "atomic_number",
        np.array([6] * n_carbon + [1] * len(hydrogen), dtype=np.uint32),
    )
    frame["atoms"] = atoms
    return frame


def _argon_frame(side: int, jitter: float = 0.25, spacing: float = 3.6) -> molpy.Frame:
    """Perturbed simple-cubic argon, side³ atoms."""
    rng = np.random.default_rng(7)
    grid = np.arange(side) * spacing
    xyz = np.array(np.meshgrid(grid, grid, grid, indexing="ij")).reshape(3, -1).T
    xyz = xyz + rng.normal(0.0, jitter, xyz.shape)
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for axis, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, column.copy())
    atoms.insert("mass", np.full(len(xyz), 39.948))
    atoms.insert("atomic_number", np.full(len(xyz), 18, dtype=np.uint32))
    atoms.insert("charge", np.zeros(len(xyz)))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(side * spacing)
    return frame


@needs("ATV_BUILD_SEMIEMPIRICAL")
def test_am1_single_point_lets_other_python_threads_run() -> None:
    frame, method = _alkane_frame(16), atv.semiempirical.AM1(charge=0)
    _assert_releases_gil(lambda: atv.single_point(frame, method))


@needs("ATV_BUILD_SEMIEMPIRICAL")
def test_am1bcc_assign_lets_other_python_threads_run() -> None:
    atoms = _alkane_frame(16)["atoms"]
    xyz = np.column_stack([atoms[k] for k in "xyz"])
    mol = molpy.Atomistic()
    added = [
        mol.add_atom(atomic_number=int(z), x=float(p[0]), y=float(p[1]), z=float(p[2]))
        for z, p in zip(atoms["atomic_number"], xyz, strict=True)
    ]
    distance = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    for i, j in np.argwhere(np.triu(distance < 1.6, 1)):
        mol.add_bond(added[i], added[j], bond_type=1, bond_number=1)
    model = atv.semiempirical.AM1BCCCharges(method=atv.semiempirical.AM1(charge=0), correction="bcc")
    _assert_releases_gil(lambda: model.assign(mol))


@needs("ATV_BUILD_MINIMIZER")
def test_minimize_lets_other_python_threads_run() -> None:
    from atomiverse.minimizer import LBFGS, ForceConverged, Minimize
    from atomiverse.neighbor import NeighborList
    from atomiverse.potentials.pair import LJCut

    opt = Minimize()
    opt.add_criterion(ForceConverged(ftol=0.05, rms_ftol=0.03, max_dtol=0.002, rms_dtol=0.001, etol=1e-5))
    opt.set_optimizer(LBFGS(memory=5, alpha0=0.01, max_ls=10))
    opt.set_neighbor(NeighborList(8.5, 0.3))
    opt.set_evaluator(LJCut(0.0104, 3.4, 8.5))
    frame = _argon_frame(6, jitter=0.1, spacing=3.4)
    _assert_releases_gil(lambda: opt.run(frame, 5000))


@needs("ATV_BUILD_MD")
def test_md_run_lets_other_python_threads_run() -> None:
    from atomiverse.md import MD
    from atomiverse.md.integrator import VelocityVerlet
    from atomiverse.neighbor import NeighborList
    from atomiverse.potentials.pair import LJCut

    md = MD(dt=1.0)
    md.set_integrator(VelocityVerlet(dt=1.0))
    md.set_neighbor(NeighborList(8.5, 0.3))
    md.set_evaluator(LJCut(0.0104, 3.4, 8.5))
    frame = _argon_frame(10, jitter=0.05)
    _assert_releases_gil(lambda: md.run(frame, 500))
