"""Static finite elements from Python (``cpu/finite_element/``).

The C++ unit tests cover the parts; this file covers what only Python
reaches: a mesh whose elements have several nodes crossing as a
``molpy.Frame``, and the answer coming back. Hooke's law for a pulled bar and Fourier's law for
a heated slab supply exact affine fields.
"""

from __future__ import annotations

import itertools

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_FEM")

fe = atv.finite_element

_YOUNGS = 70e9  # [Pa]
_POISSON = 0.33
_TRACTION = 70e6  # [Pa]
_ELEMENTS = [fe.LinearTetrahedron, fe.QuadraticTetrahedron]


def _unit_cube(element) -> tuple[np.ndarray, np.ndarray]:
    """Node positions and element nodes of a cube cut into six tetrahedra."""
    at = element.nodes()
    points = []
    for axes in itertools.permutations(range(3)):
        steps = np.eye(3)[list(axes)]
        corner = np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])
        edge = corner[1:] - corner[0]
        if np.linalg.det(edge) < 0:
            edge = edge[[0, 2, 1]]
        points.append(at @ edge)
    position, rows = np.unique(np.concatenate(points), axis=0, return_inverse=True)
    return position, rows.reshape(6, len(at)).astype(np.uint64)


def _slab(element, counts, flux):
    frame = molpy.Frame()
    if isinstance(element, tuple(_ELEMENTS)):
        points, cells = _unit_cube(element)
        tiles = [points[cells] + origin for origin in np.ndindex(counts)]
        grid, ids = np.unique(np.concatenate(tiles).reshape(-1, 3), axis=0, return_inverse=True)
        xyz = grid * [2, 3, 2] / counts
        frame["nodes"] = molpy.Block()
        elements = molpy.Block()
        elements["nodes"] = ids.reshape(-1, cells.shape[1]).astype(np.uint64)
        frame["elements"] = elements
    else:
        fe.add_brick_mesh(frame, element, counts, (0, 0, 0), (2, 3, 2))
        xyz = np.column_stack([frame["nodes"][d] for d in "xyz"])
    s = xyz[:, 0]
    nodes = frame["nodes"]
    tilted = xyz @ np.array([[2, 2, 1], [-2, 1, 2], [1, -2, 2]]) / 3
    for axis, values in zip("xyz", tilted.T, strict=True):
        nodes[axis] = values.copy()
    nodes["temperature"] = np.where(s == 0, 300.0, 0.0)
    nodes["temperature_load"] = np.zeros(len(s))
    nodes["temperature_held"] = (s == 0).astype(np.int32)
    if flux is not None:
        selected = [
            (e, f)
            for e, cell in enumerate(frame["elements"]["nodes"])
            for f, face in enumerate(element.faces())
            if all(s[cell[node]] == 2 for node, _ in face)
        ]
        boundary = molpy.Block()
        boundary["element_row"], boundary["face"] = np.array(selected, dtype=np.int32).T.copy()
        boundary["flux"] = np.full(len(selected), flux, dtype=float)
        frame["heat_flux"] = boundary
    problem = fe.StaticProblem(tol=1e-10)
    problem.set_element(element)
    problem.set_weak_form(fe.Conduction(4))
    problem.set_linear_solver(fe.BandCholesky())
    return problem, frame, s


@pytest.mark.parametrize("element", [*_ELEMENTS, fe.LinearHexahedron, fe.QuadraticHexahedron])
@pytest.mark.parametrize("counts", [(1, 1, 1), (4, 2, 2)])
@pytest.mark.parametrize("q", [12, -12])
def test_run_fourier_slab(element, counts, q):
    # Fourier's law k dT/ds = q. With k = 4 W/(m K), the 2 m slab
    # rises or falls by 6 K and conducts ±72 W through the 3 x 2 m² sink.
    problem, frame, s = _slab(element(), counts, q)
    original = {
        (block, key): np.array(frame[block][key])
        for block, columns in (
            ("nodes", ("x", "y", "z", "temperature_load", "temperature_held")),
            ("elements", ("nodes",)),
            ("heat_flux", ("element_row", "face", "flux")),
        )
        for key in columns
    }
    for _ in range(2):
        assert problem.run(frame) < 1e-10
        temperature = np.asarray(frame["nodes"]["temperature"])
        np.testing.assert_array_equal(temperature[s == 0], 300.0)
        np.testing.assert_allclose(temperature, 300 + q * s / 4, rtol=1e-8, atol=0)
        np.testing.assert_allclose(temperature - 300, q * s / 4, rtol=1e-8, atol=0)
        h = s[s > 0].min()
        sink = 4 * 6 * (temperature[s == h] - 300) / h
        np.testing.assert_allclose(sink, 6 * q, rtol=1e-8, atol=0)
        for (block, key), values in original.items():
            np.testing.assert_array_equal(frame[block][key], values)


@pytest.mark.parametrize("flux", [None, 8.0])
def test_run_adds_face_and_nodal_heat(flux):
    problem, frame, s = _slab(fe.LinearHexahedron(), (1, 1, 1), flux)
    # Four equal corner powers supply the balance of the 72 W input.
    watts = np.where(s == 2, 18.0 if flux is None else 6.0, 0.0)
    frame["nodes"]["temperature_load"] = watts.copy()
    assert problem.run(frame) < 1e-10
    np.testing.assert_allclose(frame["nodes"]["temperature"] - 300, 3 * s, rtol=1e-8, atol=0)
    np.testing.assert_array_equal(frame["nodes"]["temperature_load"], watts)


@pytest.mark.parametrize(
    "key, values",
    [
        ("face", np.array([1.0])),
        ("element_row", np.array([0.0])),
        ("flux", np.array([1], dtype=np.int32)),
        ("flux", np.array([[1.0, 2.0]])),
        ("flux", np.array([np.nan])),
        ("face", np.array([6], dtype=np.int32)),
    ],
)
def test_run_requires_valid_heat_flux(key, values):
    problem, frame, _ = _slab(fe.LinearHexahedron(), (1, 1, 1), 12)
    frame["heat_flux"][key] = values
    with pytest.raises(ValueError, match=rf"heat_flux\.{key}"):
        problem.run(frame)


def test_run_heat_flux_needs_a_sink():
    problem, frame, s = _slab(fe.LinearHexahedron(), (1, 1, 1), 12)
    frame["nodes"]["temperature_held"] = np.zeros(len(s), dtype=np.int32)
    with pytest.raises(ValueError, match="temperature_held"):
        problem.run(frame)


def _pulled_cube(element, traction=_TRACTION) -> molpy.Frame:
    position, rows = _unit_cube(element)
    load = np.zeros(len(position))
    for tetrahedron in rows:
        for face in element.faces():
            nodes = tetrahedron[[node for node, _ in face]]
            if np.all(position[nodes, 0] == 1):
                load[nodes] += traction * 0.5 * np.array([share for _, share in face])
    frame = molpy.Frame()
    nodes = molpy.Block()
    for d, axis in enumerate("xyz"):
        nodes[axis] = position[:, d].copy()
        nodes[f"u{axis}"] = np.zeros(len(position))
        nodes[f"u{axis}_load"] = load if axis == "x" else np.zeros(len(position))
        nodes[f"u{axis}_held"] = (position[:, d] == 0).astype(np.int32)
    elements = molpy.Block()
    elements["nodes"] = rows
    frame["nodes"] = nodes
    frame["elements"] = elements
    return frame


def _problem(element, linear_solver=None, *, tol=1e-6) -> fe.StaticProblem:
    problem = fe.StaticProblem(tol=tol)
    problem.set_element(element)
    problem.set_weak_form(fe.Elasticity(youngs_modulus=_YOUNGS, poisson_ratio=_POISSON))
    problem.set_linear_solver(linear_solver or fe.BandCholesky())
    return problem


def _assert_hooke(frame: molpy.Frame) -> None:
    strain = _TRACTION / _YOUNGS
    for axis, slope in zip("xyz", (strain, -_POISSON * strain, -_POISSON * strain), strict=True):
        np.testing.assert_allclose(
            frame["nodes"][f"u{axis}"],
            slope * frame["nodes"][axis],
            atol=1e-9 * strain,
        )


class TestStaticProblem:
    @pytest.mark.parametrize("element", _ELEMENTS)
    @pytest.mark.parametrize("linear_solver", [fe.BandCholesky(), fe.ConjugateGradient(tol=1e-13, max_iter=1000)])
    def test_run_writes_hookes_law_to_the_frame(self, element, linear_solver) -> None:
        frame = _pulled_cube(element())
        assert _problem(element(), linear_solver).run(frame) < 1e-10
        _assert_hooke(frame)

    def test_run_reads_column_major_element_nodes(self) -> None:
        frame = _pulled_cube(fe.QuadraticTetrahedron())
        elements = molpy.Block()
        elements["nodes"] = np.asfortranarray(np.array(frame["elements"]["nodes"]))
        frame["elements"] = elements
        _problem(fe.QuadraticTetrahedron()).run(frame)
        _assert_hooke(frame)

    def test_run_keeps_loads_and_mesh(self) -> None:
        frame = _pulled_cube(fe.LinearTetrahedron())
        before = {key: np.array(frame["nodes"][key]) for key in ("x", "ux_load", "ux_held")}
        _problem(fe.LinearTetrahedron()).run(frame)
        for key, values in before.items():
            np.testing.assert_array_equal(frame["nodes"][key], values)

    def test_run_names_a_missing_column(self) -> None:
        problem = _problem(fe.LinearTetrahedron())
        problem.set_weak_form(fe.Conduction(237))
        with pytest.raises(Exception, match="temperature"):
            problem.run(_pulled_cube(fe.LinearTetrahedron()))

    def test_run_requires_every_part(self) -> None:
        with pytest.raises(RuntimeError, match="set_weak_form"):
            fe.StaticProblem().run(_pulled_cube(fe.LinearTetrahedron()))

    def test_run_rejects_the_mesh_of_another_element(self) -> None:
        with pytest.raises(ValueError, match="4 nodes per element"):
            _problem(fe.QuadraticTetrahedron()).run(_pulled_cube(fe.LinearTetrahedron()))


def test_elasticity_volume_rule() -> None:
    material = fe.Elasticity(2.998, 0.499, volumetric_strain=fe.VolumetricStrain.Nodal)
    assert material.volumetric_strain == fe.VolumetricStrain.Nodal
    assert material.bulk_modulus == pytest.approx(1499 / 3, rel=1e-12, abs=0)
    assert fe.Elasticity(2.998, 0.499).volumetric_strain == fe.VolumetricStrain.Element
    with pytest.raises(AttributeError):
        material.volumetric_strain = fe.VolumetricStrain.Element


def test_nodal_pull_near_incompressibility() -> None:
    # Uniform tensile stress E a, roller supports on the coordinate planes.
    element = fe.LinearTetrahedron()
    frame = _pulled_cube(element, traction=0.002998)
    problem = _problem(element, tol=1e-10)
    problem.set_weak_form(fe.Elasticity(2.998, 0.499, fe.VolumetricStrain.Nodal))
    assert problem.run(frame) < 1e-10
    nodes = frame["nodes"]
    for axis, slope in zip("xyz", (0.001, -0.000499, -0.000499), strict=True):
        np.testing.assert_allclose(nodes[f"u{axis}"], slope * nodes[axis], rtol=1e-8, atol=0)
    # U = E a²/2 for unit volume.
    assert 0.5 * np.dot(nodes["ux_load"], nodes["ux"]) == pytest.approx(1.499e-6, rel=1e-8, abs=0)


def test_nodal_mixed_patch_with_held_boundary() -> None:
    # Translate the six Kuhn tetrahedra to each of eight half-size cubes.
    element = fe.LinearTetrahedron()
    corners, cells = _unit_cube(element)
    grid = np.indices((3, 3, 3)).reshape(3, -1)
    offsets = corners.astype(int) @ [9, 3, 1]
    rows = offsets[:, None] + offsets[None, :]
    frame = molpy.Frame()
    nodes, elements = molpy.Block(), molpy.Block()
    elements["nodes"] = rows[:, cells].reshape(-1, 4).astype(np.uint64)
    # Constant stress has zero divergence. Only the central vertex is free.
    x, y, z = grid / 2
    held = np.any(grid != 1, axis=0)
    for axis, pos, u in zip("xyz", (x, y, z), (x + y, 2 * y, -z), strict=True):
        nodes[axis] = pos.copy()
        nodes[f"u{axis}"] = 0.001 * u * held
        nodes[f"u{axis}_held"] = held.astype(np.int32)
        nodes[f"u{axis}_load"] = np.zeros(len(x))
    frame["nodes"], frame["elements"] = nodes, elements
    problem = _problem(element, tol=1e-10)
    problem.set_weak_form(fe.Elasticity(2.998, 0.499, fe.VolumetricStrain.Nodal))
    assert problem.run(frame) < 1e-10
    for axis, u in zip("xyz", (x + y, 2 * y, -z), strict=True):
        np.testing.assert_allclose(frame["nodes"][f"u{axis}"], 0.001 * u, rtol=1e-8, atol=0)


def test_nodal_two_apex_compliance() -> None:
    # Three shared vertices each have q=(1,-1)/24 and W=1/8. Inverting
    # K = [[6028,-2998],[-2998,4513]]/144 for a load (0.001,0)
    # gives both displacements below. Full integration leaves M at rest.
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -2]], dtype=float)
    frame = molpy.Frame()
    nodes, elements = molpy.Block(), molpy.Block()
    for axis, pos in zip("xyz", points.T, strict=True):
        nodes[axis] = pos.copy()
        nodes[f"u{axis}"] = np.zeros(5)
        nodes[f"u{axis}_held"] = np.ones(5, dtype=np.int32)
        nodes[f"u{axis}_load"] = np.zeros(5)
    nodes["uz_held"] = np.array([1, 1, 1, 0, 0], dtype=np.int32)
    nodes["uz_load"] = np.array([0, 0, 0, 0.001, 0])
    elements["nodes"] = np.array([[0, 1, 2, 3], [0, 2, 1, 4]], dtype=np.uint64)
    frame["nodes"], frame["elements"] = nodes, elements
    problem = _problem(fe.LinearTetrahedron(), tol=1e-10)
    problem.set_weak_form(fe.Elasticity(2.998, 0.499))
    assert problem.run(frame) < 1e-10
    assert frame["nodes"]["uz"][4] == 0
    problem.set_weak_form(fe.Elasticity(2.998, 0.499, fe.VolumetricStrain.Nodal))
    assert problem.run(frame) < 1e-10
    np.testing.assert_allclose(frame["nodes"]["uz"][3:], [4513 / 126502500, 1499 / 63251250], rtol=1e-8, atol=0)


def test_bar_follows_hooke() -> None:
    """A bar of two segments, held at x = 0 and pulled at x = 3: u = F x / EA."""
    frame = molpy.Frame()
    nodes = molpy.Block()
    nodes["x"] = np.array([0.0, 1.0, 3.0])
    nodes["y"] = np.zeros(3)
    nodes["z"] = np.zeros(3)
    nodes["ux"] = np.zeros(3)
    nodes["ux_load"] = np.array([0.0, 0.0, 5.0])
    nodes["ux_held"] = np.array([1, 0, 0], dtype=np.int32)
    elements = molpy.Block()
    elements["nodes"] = np.array([[0, 1], [1, 2]], dtype=np.uint64)
    frame["nodes"] = nodes
    frame["elements"] = elements
    problem = fe.StaticProblem()
    problem.set_element(fe.LinearSegment())
    problem.set_weak_form(fe.AxialBar(axial_stiffness=100.0))
    problem.set_linear_solver(fe.BandCholesky())
    problem.run(frame)
    np.testing.assert_allclose(frame["nodes"]["ux"], [0.0, 0.05, 0.15], atol=1e-14)


def test_hexahedron_stretches_and_narrows() -> None:
    """One unit cell pulled along x: strain F / E, and -nu F / E across."""
    element, force, youngs, poisson = fe.LinearHexahedron(), 2.0, 100.0, 0.3
    position = element.nodes()
    frame = molpy.Frame()
    nodes = molpy.Block()
    for d, axis in enumerate("xyz"):
        nodes[axis] = position[:, d].copy()
        nodes[f"u{axis}"] = np.zeros(8)
        nodes[f"u{axis}_load"] = np.zeros(8)
        nodes[f"u{axis}_held"] = (position[:, d] == 0).astype(np.int32)
    load = np.zeros(8)
    for face in element.faces():
        if all(position[node, 0] == 1 for node, _ in face):
            for node, share in face:
                load[node] += force * share
    nodes["ux_load"] = load
    elements = molpy.Block()
    elements["nodes"] = np.arange(8, dtype=np.uint64).reshape(1, 8)
    frame["nodes"] = nodes
    frame["elements"] = elements
    problem = fe.StaticProblem()
    problem.set_element(element)
    problem.set_weak_form(fe.Elasticity(youngs_modulus=youngs, poisson_ratio=poisson))
    problem.set_linear_solver(fe.BandCholesky())
    problem.run(frame)
    strain = force / youngs
    for d, (axis, exact) in enumerate(zip("xyz", (strain, -poisson * strain, -poisson * strain), strict=True)):
        np.testing.assert_allclose(frame["nodes"][f"u{axis}"], exact * position[:, d], atol=1e-14)


# Exact uniaxial stress law evaluated with Python 3.12.3 fractions.Fraction.
# E=200000, ν=0.3, Y=200, H=20000 (MPa). For t=E(e-p) and virgin p=α=0,
# d=max(0, |t|-Y-Hα)/(E+H), p+=sign(t)d, α+=d, σ=E(e-p), ey=-νσ/E-p/2.
# Total axial and lateral microstrain, stress [MPa], signed axial plastic
# microstrain and accumulated equivalent plastic microstrain.
_J2_PATH = [
    (500, -150, 100, 0, 0),
    (1550, -565, 210, 500, 500),
    (2100, -830, 220, 1000, 1000),
    (3200, -1360, 240, 2000, 2000),
    (2600, -1180, 120, 2000, 2000),
    (2000, -1000, 0, 2000, 2000),
    (2500, -1150, 100, 2000, 2000),
    (3750, -1625, 250, 2500, 2500),
    (4300, -1890, 260, 3000, 3000),
    (3000, -1500, 0, 3000, 3000),
    (1150, -845, -270, 2500, 3500),
    (2500, -1250, 0, 2500, 3500),
]
_COMPONENTS = ("xx", "yy", "zz", "xy", "yz", "xz")


def _plastic_cube(element):
    frame = _pulled_cube(element, 1.0)
    points = molpy.Block()
    count = 6 * element.points_per_element
    for name in _COMPONENTS:
        points["plastic_" + name] = np.zeros(count)
    points["equivalent_plastic_strain"] = np.zeros(count)
    points["marker"] = np.arange(count, dtype=np.int32)
    frame["j2"] = points
    return frame


def _plastic_problem(element, max_iter=30):
    problem = fe.J2Plasticity(200000, 0.3, 200, 20000, max_iter=max_iter)
    problem.set_element(element)
    problem.set_linear_solver(fe.BandCholesky())
    return problem


def _free_residual(frame):
    # Constant tetrahedral gradients from inversion of the nodal affine basis.
    nodes = frame["nodes"]
    xyz = np.column_stack([nodes[k] for k in "xyz"])
    applied = np.column_stack([nodes[f"u{k}_load"] for k in "xyz"])
    held = np.column_stack([nodes[f"u{k}_held"] for k in "xyz"])
    imbalance = applied.copy()
    for i, rows in enumerate(frame["elements"]["nodes"]):
        basis = np.column_stack([np.ones(4), xyz[rows]])
        gradients = np.linalg.inv(basis)[1:].T
        xx, yy, zz, xy, yz, xz = (frame["j2"]["stress_" + name][i] for name in _COMPONENTS)
        stress = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        imbalance[rows] -= np.linalg.det(basis) / 6 * gradients @ stress
    return np.linalg.norm(imbalance[held == 0]) / (np.linalg.norm(applied[held == 0]) or 200)


def _check_pin(frame, pin):
    ex, ey, sigma, p, alpha = pin
    nodes, points = frame["nodes"], frame["j2"]
    for axis, strain in zip("xyz", (ex, ey, ey), strict=True):
        np.testing.assert_allclose(nodes["u" + axis], nodes[axis] * (strain * 1e-6), rtol=1e-8, atol=1e-15)
    for name, plastic in zip(_COMPONENTS, (p, -p / 2, -p / 2, 0, 0, 0), strict=True):
        expected = sigma if name == "xx" else 0
        np.testing.assert_allclose(points["stress_" + name], expected, rtol=1e-8, atol=0 if expected else 1e-10)
        np.testing.assert_allclose(points["plastic_" + name], plastic * 1e-6, rtol=1e-8, atol=0 if plastic else 1e-15)
    np.testing.assert_allclose(points["equivalent_plastic_strain"], alpha * 1e-6, rtol=1e-8, atol=0 if alpha else 1e-15)
    np.testing.assert_array_equal(points["marker"], np.arange(6))
    assert _free_residual(frame) < 1e-10


class TestJ2Plasticity:
    @pytest.mark.parametrize("prescribed", [False, True])
    def test_run_uniaxial_cycle(self, prescribed):
        element = fe.LinearTetrahedron()
        frame = _plastic_cube(element)
        weights = frame["nodes"]["ux_load"].copy()
        problem = _plastic_problem(element)
        stresses = []
        for i, pin in enumerate(_J2_PATH):
            if i == 6:
                frame = frame.copy()
                problem = _plastic_problem(element)
            nodes = frame["nodes"]
            if prescribed:
                nodes["ux_held"] = np.ones(8, dtype=np.int32)
                nodes["ux"] = nodes["x"] * (pin[0] * 1e-6)
                nodes["ux_load"] = np.zeros(8)
            else:
                nodes["ux_load"] = weights * pin[2]
            assert problem.run(frame) < 1e-10
            _check_pin(frame, pin)
            stresses.append(frame["j2"]["stress_xx"][0])
        # Secants with both ends on the same branch only.
        for a, b, slope in [(1, 3, 200000 / 11), (3, 5, 200000), (5, 6, 200000), (7, 8, 200000 / 11), (10, 11, 200000)]:
            observed = (stresses[b] - stresses[a]) / ((_J2_PATH[b][0] - _J2_PATH[a][0]) * 1e-6)
            assert observed == pytest.approx(slope, rel=1e-8)

    def test_run_unloads_from_an_initial_guess_outside_yield(self):
        element = fe.LinearTetrahedron()
        frame = _plastic_cube(element)
        weights = frame["nodes"]["ux_load"].copy()
        problem = _plastic_problem(element)
        frame["nodes"]["ux_load"] = weights * 240
        problem.run(frame)
        # A full Newton step on the plastic tangent would overshoot into compression.
        for axis in "xyz":
            frame["nodes"]["u" + axis] = frame["nodes"]["u" + axis] * 1.01
        frame["nodes"]["ux_load"] = weights * 120
        assert problem.run(frame) < 1e-10
        _check_pin(frame, _J2_PATH[4])

    def test_run_checks_equilibrium_after_last_correction(self):
        element = fe.LinearTetrahedron()
        frame = _plastic_cube(element)
        frame["nodes"]["ux_load"] = frame["nodes"]["ux_load"] * 100
        assert _plastic_problem(element, 1).run(frame) < 1e-10
        _check_pin(frame, _J2_PATH[0])

    def test_run_rolls_back_plastic_trial_and_retries(self):
        element = fe.LinearTetrahedron()
        frame = _plastic_cube(element)
        weights = frame["nodes"]["ux_load"].copy()
        problem = _plastic_problem(element)
        for pin in _J2_PATH[:6]:
            frame["nodes"]["ux_load"] = weights * pin[2]
            problem.run(frame)
        frame["nodes"]["ux_load"] = weights * 250
        before = frame.copy()
        # The first elastic correction crosses the hardened yield stress of 240 MPa.
        with pytest.raises(RuntimeError, match="correction limit"):
            _plastic_problem(element, 1).run(frame)
        for block in ("nodes", "j2"):
            for name in before[block]:
                np.testing.assert_array_equal(frame[block][name], before[block][name])
        assert problem.run(frame) < 1e-10
        _check_pin(frame, _J2_PATH[7])

    def test_run_all_held_uses_each_points_own_history(self):
        element = fe.QuadraticTetrahedron()
        frame = _plastic_cube(element)
        for axis in "xyz":
            frame["nodes"][f"u{axis}_held"] = np.ones(frame["nodes"].n_rows, dtype=np.int32)
        # Pure shear at different points below yield, σxy = -2G εp_xy.
        p = np.arange(24) * 1e-6
        frame["j2"]["plastic_xy"] = p
        frame["j2"]["equivalent_plastic_strain"] = 2 * p / np.sqrt(3)
        assert _plastic_problem(element).run(frame) == 0
        np.testing.assert_allclose(frame["j2"]["stress_xy"], -200000 / 1.3 * p, rtol=1e-12)
        np.testing.assert_array_equal(frame["j2"]["plastic_xy"], p)

    @pytest.mark.parametrize(
        "key,bad",
        [
            ("plastic_xx", np.ones(6)),
            ("plastic_yz", np.full(6, np.nan)),
            ("equivalent_plastic_strain", -np.ones(6)),
            ("plastic_xy", np.zeros((6, 2))),
            ("stress_xz", np.zeros((6, 2))),
        ],
    )
    def test_run_rejects_bad_point_column(self, key, bad):
        element = fe.LinearTetrahedron()
        frame = _plastic_cube(element)
        frame["j2"][key] = bad
        with pytest.raises(ValueError, match=r"plastic strain|one value per row"):
            _plastic_problem(element).run(frame)
