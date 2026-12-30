"""The package is one module per category, loaded on first use, with no flat names."""

from __future__ import annotations

import importlib
import subprocess
import sys

import atomiverse as atv
import pytest
from _domains import built, needs
from atomiverse._binding import MissingDomainError, _cpp, extension_available

# The build flag each module needs to import.
_MODULE_FLAGS: dict[str, tuple[str, ...]] = {
    "atomiverse.md": ("ATV_BUILD_MD",),
    "atomiverse.md.barostat": ("ATV_BUILD_MD",),
    "atomiverse.md.integrator": ("ATV_BUILD_MD",),
    "atomiverse.md.thermostat": ("ATV_BUILD_MD",),
    "atomiverse.recorder": ("ATV_BUILD_MD",),
    "atomiverse.minimizer": ("ATV_BUILD_MINIMIZER",),
    "atomiverse.bias": ("ATV_BUILD_PATH",),
    "atomiverse.path": ("ATV_BUILD_PATH",),
    "atomiverse.neighbor": ("ATV_BUILD_POTENTIALS",),
    "atomiverse.potentials": ("ATV_BUILD_POTENTIALS",),
    "atomiverse.potentials.pair": ("ATV_BUILD_POTENTIALS",),
    "atomiverse.potentials.bond": ("ATV_BUILD_POTENTIALS",),
    "atomiverse.potentials.angle": ("ATV_BUILD_POTENTIALS",),
    "atomiverse.potentials.dihedral": ("ATV_BUILD_POTENTIALS",),
    "atomiverse.potentials.improper": ("ATV_BUILD_POTENTIALS",),
    "atomiverse.longrange": ("ATV_BUILD_POTENTIALS",),
    "atomiverse.forcefield": ("ATV_BUILD_POTENTIALS",),
    "atomiverse.montecarlo": ("ATV_BUILD_MC",),
    "atomiverse.perturbation": ("ATV_BUILD_POTENTIALS",),
    "atomiverse.semiempirical": ("ATV_BUILD_SEMIEMPIRICAL",),
    "atomiverse.gpw": ("ATV_BUILD_GPW",),
    "atomiverse.pw": ("ATV_BUILD_PW",),
    "atomiverse.scf": ("ATV_BUILD_HF",),
    "atomiverse.vibration": ("ATV_BUILD_VIB",),
    "atomiverse.finite_element": ("ATV_BUILD_FEM",),
    "atomiverse.multiscale": ("ATV_BUILD_FEM", "ATV_BUILD_MD"),
}


def _absent(*flags: str) -> pytest.MarkDecorator:
    """Run only on an extension that is present but lacks ``flags``."""
    return pytest.mark.skipif(
        not extension_available() or built(*flags),
        reason="needs an extension built without " + " and ".join(flags),
    )


def test_every_module_resolves_from_the_package_alone() -> None:
    """``atv.md.integrator`` works after ``import atomiverse`` and nothing else.

    A fresh interpreter, since this process has already imported the modules,
    which sets the attributes and hides a gap.
    """
    paths = [m for m, flags in _MODULE_FLAGS.items() if built(*flags)]
    script = (
        "import importlib, operator, sys\nimport atomiverse\n"
        f"for m in {paths!r}:\n"
        "    found = operator.attrgetter(m.removeprefix('atomiverse.'))(atomiverse)\n"
        "    assert found is importlib.import_module(m), m\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_top_level_holds_categories_and_the_two_entry_points() -> None:
    public = {n for n in dir(atv) if not n.startswith("_")}
    classes = {n for n in public if isinstance(getattr(atv, n, None), type)}
    assert classes <= {"Evaluate", "MissingDomainError"}
    for flat in ("PairLJCut", "LJCut", "MD", "RHF", "GFN1", "VelocityVerlet"):
        assert not hasattr(atv, flat)


@pytest.mark.parametrize(
    "module_name",
    [pytest.param(m, marks=_absent(*f)) for m, f in _MODULE_FLAGS.items() if len(f) == 1],
)
def test_missing_module_names_its_flag(module_name: str) -> None:
    (flag,) = _MODULE_FLAGS[module_name]
    with pytest.raises(MissingDomainError, match=flag):
        importlib.import_module(module_name)
    parent, _, leaf = module_name.rpartition(".")
    if parent == "atomiverse":
        with pytest.raises(AttributeError, match=flag):
            getattr(atv, leaf)


@pytest.mark.parametrize(
    "path,native",
    [
        pytest.param("md.MD", "_CudaMD", marks=needs("ATV_BUILD_MD")),
        pytest.param("minimizer.Minimize", "_CudaMinimize", marks=needs("ATV_BUILD_MINIMIZER")),
    ],
)
def test_cuda_device_without_cuda_build_raises(path: str, native: str) -> None:
    module, name = path.split(".")
    driver = getattr(importlib.import_module(f"atomiverse.{module}"), name)
    if hasattr(_cpp, native):
        assert driver(device="cuda").device == "cuda"
    else:
        with pytest.raises(ValueError, match=r"(?i)cuda"):
            driver(device="cuda")
