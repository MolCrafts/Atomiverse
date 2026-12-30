"""Anchored modes of a Dirichlet chain, including degenerate Cartesian triplets."""

import math

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_VIB", "ATV_BUILD_POTENTIALS")

import atomiverse as atv


def chain(n, *, order=None, transverse=False, fixed=None, numbers=None, axis_tags=None):
    """n mobile carbons and two end anchors, with bonds in physical order."""
    size = n + 2
    if order is None:
        order = np.arange(size)
    rows = np.argsort(order).astype(np.uint32)
    tags = 7 + 11 * np.arange(size, dtype=np.int32)
    f = molpy.Frame()
    f.meta["units_style"] = "metal"
    f.box = molpy.Box.cube(size + 5.0)
    atoms = molpy.Block()
    atoms.insert("tag", tags[order])
    atoms.insert("atomic_number", np.asarray(numbers if numbers is not None else [6] * size, dtype=np.uint32)[order])
    atoms.insert("x", np.arange(1.0, size + 1)[order])
    for d in "yz":
        atoms.insert(d, np.ones(size))
    if fixed is None:
        fixed = np.zeros(size, dtype=np.int32)
        fixed[[0, -1]] = 1
    if len(fixed):
        atoms.insert("fixed", fixed[order])
    f["atoms"] = atoms
    if transverse:
        axes = molpy.Block()
        selected = tags[::-1].copy() if axis_tags is None else np.array(axis_tags, dtype=np.int32)
        axes.insert("tag", selected)
        for d in "xyz":
            axes.insert("fixed_" + d, np.full(len(selected), int(d != "x"), dtype=np.int32))
        f["fixed_axes"] = axes
    bonds = molpy.Block()
    bonds.insert("atomi", rows[:-1])
    bonds.insert("atomj", rows[1:])
    bonds.insert("type_id", np.zeros(size - 1, dtype=np.uint32))
    f["bonds"] = bonds
    return f


def driver(k=2.0, **kwargs):
    h = atv.vibration.Hessian(device="cpu", **kwargs)
    h.set_evaluator(atv.potentials.bond.Harmonic([k], [0.0]))
    return h


# Dirichlet chain, K=2 eV/Å², r0=0, k=2K, m=12.011 u (IUPAC 2013).
# Python 3.12.3 math, CODATA 2014. With t=j*pi/(n+1), lambda=4*k/m*sin²(t/2),
# nu=sqrt(lambda*e*1e20/u)/(2*pi*c*100). Each active axis has this spectrum.
@pytest.mark.parametrize("spectrum", [[425.584192435108], [230.3245052297491, 425.584192435108, 556.0525442725332]])
@pytest.mark.parametrize("width", [1, 3])
@pytest.mark.parametrize("permuted", [False, True])
def test_run_partial_dirichlet_eigenspaces(spectrum, width, permuted):
    n = len(spectrum)
    order = np.arange(n + 2)
    if permuted:
        order = np.roll(order[::-1], 1)
    f = chain(n, order=order, transverse=width == 1)
    r = driver().run_partial(f)
    assert isinstance(r, atv.vibration.PartialHessianResult)
    assert r.n_atoms == n + 2 and r.units == "eV/Angstrom^2"
    assert r.n_imaginary == 0
    for name in ("is_linear", "zpe", "g_tot", "cv_tot", "cp_tot", "heat_capacities"):
        assert not hasattr(r, name)
    with pytest.raises(AttributeError):
        r.n_atoms = 0

    mobile = [3 * i + d for i, site in enumerate(order) if 1 <= site <= n for d in range(width)]
    np.testing.assert_array_equal(r.mobile_coordinates, mobile)
    # The end bonds still supply one k on each terminal diagonal.
    a = np.diag(np.full(n, 8.0))
    a -= 4 * (np.eye(n, k=1) + np.eye(n, k=-1))
    sites = order[(order > 0) & (order <= n)] - 1
    h = np.kron(a[np.ix_(sites, sites)], np.eye(width))
    np.testing.assert_allclose(r.hessian, h, rtol=1e-8, atol=1e-11)
    np.testing.assert_allclose(r.frequencies, np.repeat(spectrum, width), rtol=1e-8, atol=0)
    q = r.normal_modes
    assert q.shape == (3 * (n + 2), n * width)
    fixed = np.delete(np.arange(q.shape[0]), mobile)
    np.testing.assert_array_equal(q[fixed], 0)
    np.testing.assert_allclose(q.T @ q, np.eye(n * width), rtol=1e-8, atol=1e-11)
    for j in range(1, n + 1):
        # The orthonormal sine basis determines the projector, including
        # arbitrary rotations among the three equal-frequency modes.
        sine = np.sqrt(2 / (n + 1)) * np.sin(j * np.pi * order / (n + 1))
        sine[(order == 0) | (order == n + 1)] = 0
        projector = np.kron(np.outer(sine, sine), np.diag([1, width == 3, width == 3]))
        block = q[:, (j - 1) * width : j * width]
        np.testing.assert_allclose(block @ block.T, projector, rtol=1e-8, atol=1e-11)


@pytest.mark.parametrize("units, k, r0", [("metal", 2.0, 0.5), ("nano", 32043.53268, 0.05)])
def test_run_partial_keeps_physical_displacement(units, k, r0):
    # Two 1 Å bonds, K = 2 eV/Å², r0 = 0.5 Å. In nano, 1 nm = 10 Å and 1 eV = 160.2176634 zJ.
    h = atv.vibration.Hessian(device="cpu")
    h.set_units(units)
    h.set_evaluator(atv.potentials.bond.Harmonic([k], [r0]))
    result = h.run_partial(chain(1))
    # At transverse offset y, the two bonds give F_y = -4K y (1 - r0 / sqrt(1 + y²)).
    # Unlike a zero-rest-length spring, this measures the physical step in the central difference.
    transverse = 8 * (1 - 0.5 / math.hypot(1, 0.001))
    np.testing.assert_allclose(result.hessian, np.diag([8, transverse, transverse]), rtol=1e-8, atol=1e-11)


def test_run_partial_projectors_across_coordinate_precision_boundary():
    # The 64 mobile sites straddle x = 2048 Å, where the floating-point spacing doubles.
    fixed = np.ones(4096, dtype=np.int32)
    fixed[2016:2080] = 0
    result = driver().run_partial(chain(4094, fixed=fixed))
    q = result.normal_modes[3 * 2016 : 3 * 2080]
    # Dirichlet eigenfunctions on sites 1..64 vanish at the two anchors 0 and 65.
    sites = np.arange(1, 65)
    for j in sites:
        sine = np.sqrt(2 / 65) * np.sin(j * np.pi * sites / 65)
        projector = np.kron(np.outer(sine, sine), np.eye(3))
        block = q[:, 3 * (j - 1) : 3 * j]
        actual = block @ block.T
        assert np.linalg.norm(actual - projector) <= 1e-8 * np.linalg.norm(projector)
        np.testing.assert_allclose(actual, projector, rtol=1e-8, atol=1e-11)


@pytest.mark.parametrize("numbers,m1,m2", [([6, 1, 8, 6], 1.008, 15.999), ([6, 26, 79, 6], 55.845, 196.966569)])
def test_run_partial_uses_original_atom_masses(numbers, m1, m2):
    r = driver().run_partial(chain(2, numbers=numbers, transverse=True))
    # Two mobile sites with IUPAC 2013 weights. The diagonal is 8/m_i
    # and the off-diagonal coupling is -4/sqrt(m1*m2).
    center = 4 / m1 + 4 / m2
    delta = math.hypot(4 / m1 - 4 / m2, 4 / math.sqrt(m1 * m2))
    conversion = math.sqrt(1.6021766208e-19 * 1e20 * 6.022140857e26) / (2 * math.pi * 29979245800)
    np.testing.assert_allclose(r.frequencies, conversion * np.sqrt([center - delta, center + delta]), rtol=1e-8, atol=0)


@pytest.mark.parametrize("k", [-2.0, 0.0])
def test_run_partial_retains_unstable_and_flat_modes(k, tmp_path):
    report = tmp_path / "partial.tsv"
    h = driver(k, frequency_tsv=str(report), mode_xyz_prefix=str(tmp_path / "partial"))
    result = h.run_partial(chain(1, transverse=True))
    assert result.n_imaginary == int(k < 0)
    np.testing.assert_allclose(result.frequencies, [-425.584192435108 if k else 0.0], rtol=1e-8, atol=0)
    lines = report.read_text().splitlines()
    assert lines[1].split("\t")[2] == ("imaginary" if k < 0 else "real")
    assert lines[2:] == ["# n_modes\t1", f"# n_imaginary\t{result.n_imaginary}"]
    assert not list(tmp_path.glob("*.xyz"))


def test_run_partial_refreshes_mask_and_preserves_molecular_cache(tmp_path):
    report = tmp_path / "partial.tsv"
    h = driver(frequency_tsv=str(report), mode_xyz_prefix=str(tmp_path / "partial"))
    f = chain(1)
    first = h.run_partial(f)
    assert "# n_modes\t3" in report.read_text() and "hartree" not in report.read_text()
    assert len(list(tmp_path.glob("partial_mode*.xyz"))) == 3
    with pytest.raises(RuntimeError, match="last_result"):
        h.last_result()
    with pytest.raises(RuntimeError, match="already run"):
        h.set_evaluator(atv.potentials.bond.Harmonic([1.0], [0.0]))
    full = h.run(chain(1, fixed=[]))
    assert full.is_linear and full.frequencies.size == 4
    assert h.run_partial(chain(1, transverse=True, numbers=[1, 6, 8])).hessian.shape == (1, 1)
    lines = (tmp_path / "partial_mode0.xyz").read_text().splitlines()
    # The quarter-period frame moves only the central carbon along x.
    start = lines[2:5]
    peak = lines[27:30]
    assert [row.split()[0] for row in start] == ["H", "C", "O"]
    assert peak[0] == start[0] and peak[2] == start[2]
    assert peak[1].split()[2:] == start[1].split()[2:]
    assert abs(float(peak[1].split()[1]) - float(start[1].split()[1])) == pytest.approx(0.5)
    np.testing.assert_array_equal(h.last_result().frequencies, full.frequencies)
    assert first.hessian.shape == (3, 3)
    np.testing.assert_array_equal(f["atoms"]["x"], [1, 2, 3])
    with pytest.raises(ValueError, match="run_partial"):
        h.run(f)
    with pytest.raises(ValueError, match="run_partial"):
        h.run_from_cartesian(f, np.eye(9))


@pytest.mark.parametrize("flags", [[], [0, 0, 0], [1, 1, 1], [1, 2, 0]])
def test_run_partial_requires_nontrivial_binary_mask(flags):
    with pytest.raises(ValueError, match="fixed"):
        driver().run_partial(chain(1, fixed=np.array(flags, dtype=np.int32)))


@pytest.mark.parametrize("tags", [[7, 7], [999]])
def test_run_partial_requires_known_unique_axis_tags(tags):
    with pytest.raises(ValueError, match="fixed_axes"):
        driver().run_partial(chain(1, transverse=True, axis_tags=tags))


def test_run_partial_locks_configuration_before_mobile_count_check():
    h = atv.vibration.Hessian(device="cpu")
    h.run_from_cartesian(chain(1, fixed=[]), np.eye(9))
    bond = atv.potentials.bond.Harmonic([2.0], [0.0])
    h.set_evaluator(bond)
    with pytest.raises(ValueError, match="fixed"):
        h.run_partial(chain(1, fixed=np.zeros(3, dtype=np.int32)))
    with pytest.raises(RuntimeError, match="already run"):
        h.set_evaluator(bond)
