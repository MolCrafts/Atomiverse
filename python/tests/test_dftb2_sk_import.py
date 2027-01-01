"""Directory ownership and input validation for molecular SKF tables."""

import shutil
from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv

TABLES = Path(__file__).resolve().parents[2] / "tests/data/skf/a"


def test_import_owns_tables(tmp_path):
    se = atv.semiempirical
    directory = shutil.copytree(TABLES, tmp_path / "tables")
    method = se.DFTB2(sk_set=se.SlaterKosterSet(directory), boundary=se.DftbBoundary.cluster)
    shutil.rmtree(directory)
    assert isinstance(method.sk_set, se.SlaterKosterSet)
    atoms = {"atomic_number": np.array([1, 1], dtype=np.uint32)}
    atoms.update(x=np.array([0.0, 0.74]), y=np.zeros(2), z=np.zeros(2))
    frame = molpy.Frame({"atoms": atoms})
    frame.meta["units_style"] = "electronic"
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3) and np.isfinite(forces).all()
    assert frame.meta["energy"] == method.last_energy()
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
    with pytest.raises(ValueError, match="cluster"):
        se.DFTB2(method.sk_set, boundary=se.DftbBoundary.lattice)
    with pytest.raises(ValueError, match="s8, a1 and a2"):
        method.set_dispersion(se.DftbD4())


def test_import_needs_reverse_pair(tmp_path):
    directory = shutil.copytree(TABLES, tmp_path / "tables")
    (directory / "O-H.skf").unlink()
    with pytest.raises(ValueError, match=r"O-H\.skf"):
        atv.semiempirical.SlaterKosterSet(directory)


@pytest.mark.parametrize(
    "old, new",
    [
        ("0.4, 12", "0.0, 12"),
        ("0.4, 12", "0.4, 20"),
        ("0.4, 12", "0.4, 11"),
        ("0.4, 12", "0.5, 12"),
        ("0.4, 12", "@ extended"),
        ("0.4, 12", "0.4, 10.5"),
        ("8*0", "7*0"),
        ("8*0", "1.0 7*0"),
        ("8*0", "nan 7*0"),
        ("2.0 4.0", "2.1 4.0"),
        ("Spline", "Polynomial"),
    ],
)
def test_import_rejects_invalid_table(tmp_path, old, new):
    directory = shutil.copytree(TABLES, tmp_path / "tables")
    file = directory / "H-O.skf"
    file.write_text(file.read_text().replace(old, new, 1))
    with pytest.raises(ValueError, match=r"H-O\.skf"):
        atv.semiempirical.SlaterKosterSet(directory)
