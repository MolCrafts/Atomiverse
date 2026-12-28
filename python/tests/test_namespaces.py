"""Namespaced package layout tests (spec: python-api-namespaces-am1).

The atomiverse package mirrors the C++ backend directory layering as deep
canonical namespaces (``atv.potentials.pair.LJCut``,
``atv.md.integrator.VelocityVerlet``, ``atv.neighbor.NeighborList``,
``atv.montecarlo.GCMC``, ...). The deep path is the single source of truth;
the top-level LAMMPS-style composite names (``atv.PairLJCut``, ...) are
identity re-exports of the SAME class object —
``atv.PairLJCut is atv.potentials.pair.LJCut``.

Also pins the user ruling that backend selection is a ``device=``
constructor parameter (PyTorch convention), never a namespace axis:
``device="cpu"`` is the default and only accepted value in v1; any other
value (e.g. ``"cuda"``) raises ``ValueError`` naming the missing CUDA
bindings BEFORE any compute happens.

No new reference values — the LJ smoke reuses the verified conftest
parameters (Ar, epsilon=0.0104 eV, sigma=3.4 A).
"""

from __future__ import annotations

import json

import importlib
import subprocess
import sys

import numpy as np
import pytest
import molpy

import atomiverse as av
from atomiverse._binding import MissingDomainError, _cpp, extension_available
from _domains import built, needs
from _public_names import PUBLIC_NAMES

# Short-circuited on ``extension_available()``: the missing-extension
# sentinel raises ImportError from ``__getattr__``, so a bare
# ``hasattr(_cpp, ...)`` would break collection on a pure-Python wheel
# instead of letting conftest skip the file (idiom from test_md.py).
_HAS_PW: bool = extension_available() and hasattr(_cpp, "PW")
_HAS_CUDA_HF: bool = extension_available() and hasattr(_cpp, "CudaRHF")

# ── Mapping under test: (top-level name, deep module, deep name) ─────
# Every public name of ``_public_names.py``, plus the types that are reachable
# by attribute only. The deep name drops the category prefix the top-level
# composite name carries (``PairBuck`` -> ``potentials.pair.Buck``).

_PW_MAPPING: tuple[tuple[str, str, str], ...] = (
    (
        ("PW", "atomiverse.pw", "PW"),
        ("PWResult", "atomiverse.pw", "PWResult"),
    )
    if _HAS_PW
    else ()
)

_MAPPING = (
    tuple((name, row[0], row[1]) for name, row in PUBLIC_NAMES.items()) + _PW_MAPPING
)

# The domain each deep module needs to import. driver spans hf and am1 and
# imports on any build; it checks the evaluator's domain when called.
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
    "atomiverse.driver": (),
    "atomiverse.perturbation": ("ATV_BUILD_POTENTIALS",),
    "atomiverse.semiempirical": ("ATV_BUILD_SEMIEMPIRICAL",),
    "atomiverse.gpw": ("ATV_BUILD_GPW",),
    "atomiverse.pw": ("ATV_BUILD_PW",),
    "atomiverse.scf": ("ATV_BUILD_HF",),
    "atomiverse.vibration": ("ATV_BUILD_VIB",),
    "atomiverse.finite_element": ("ATV_BUILD_FEM",),
    "atomiverse.multiscale": ("ATV_BUILD_FEM", "ATV_BUILD_MD"),
}

_DEEP_MODULES: tuple[str, ...] = tuple(_MODULE_FLAGS)


def _needs_name(name: str, module: str) -> pytest.MarkDecorator:
    """Skip mark for a top-level name on an extension that does not carry it."""
    if name.startswith("Cuda"):
        return pytest.mark.skipif(not _HAS_CUDA_HF, reason="needs a CUDA HF build")
    return needs(*_MODULE_FLAGS[module], *PUBLIC_NAMES.get(name, ())[2:])


# ── Deep modules importable ─────────────────────────────────────────


class TestDeepModulesImportable:
    @pytest.mark.parametrize(
        "module_name",
        [pytest.param(m, marks=needs(*_MODULE_FLAGS[m])) for m in _DEEP_MODULES],
    )
    def test_deep_module_imports(self, module_name: str) -> None:
        """Each deep canonical module imports on its own."""
        importlib.import_module(module_name)

    @pytest.mark.parametrize(
        "module_name",
        [pytest.param(m, marks=needs(*_MODULE_FLAGS[m])) for m in _DEEP_MODULES],
    )
    def test_deep_path_resolves_after_importing_only_the_package(
        self, module_name: str
    ) -> None:
        """``av.md.integrator`` works in an interpreter that has imported
        nothing but ``atomiverse``.

        A fresh interpreter per path: this process has already imported every
        deep module, which sets the attributes and hides a gap.
        """
        path = module_name.removeprefix("atomiverse.")
        script = (
            "import importlib\n"
            "import atomiverse as av\n"
            f"assert av.{path} is importlib.import_module({module_name!r})\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


# ── Top-level names are identity re-exports of the deep truth ───────


class TestTopLevelIdentity:
    @pytest.mark.parametrize(
        "top_name,deep_module,deep_name",
        [
            pytest.param(
                *row,
                id=row[0],
                marks=_needs_name(row[0], row[1]),
            )
            for row in _MAPPING
        ],
    )
    def test_top_level_is_deep_object(
        self, top_name: str, deep_module: str, deep_name: str
    ) -> None:
        """atv.<TopName> is the very same object as <deep.path.Name>."""
        deep_obj = getattr(importlib.import_module(deep_module), deep_name)
        assert getattr(av, top_name) is deep_obj, (
            f"atomiverse.{top_name} must be an identity re-export of "
            f"{deep_module}.{deep_name}"
        )


# ── device= parameter (constructor axis, v1 cpu-only) ───────────────


class TestDeviceParameter:
    @needs("ATV_BUILD_MD")
    def test_md_default_device_constructible(self) -> None:
        """MD(dt=...) with no device argument defaults to cpu."""
        from atomiverse.md import MD

        assert MD(dt=0.001) is not None

    @needs("ATV_BUILD_MD")
    def test_md_explicit_cpu_constructible(self) -> None:
        """MD(dt=..., device="cpu") is accepted."""
        from atomiverse.md import MD

        assert MD(dt=0.001, device="cpu") is not None

    @needs("ATV_BUILD_MD")
    def test_md_cpu_device_runs_lj_smoke(self, argon_frame: "molpy.Frame") -> None:
        """MD(device="cpu") runs the conftest LJ smoke to a finite energy."""
        from atomiverse.md import MD, InitVelocity
        from atomiverse.neighbor import NeighborList
        from atomiverse.potentials.pair import LJCut

        from atomiverse.md.integrator import VelocityVerlet

        cutoff = 8.5
        sim = MD(device="cpu")
        sim.set_integrator(VelocityVerlet(0.001))
        sim.set_observer(InitVelocity(10.0, 42))
        sim.set_neighbor(NeighborList(cutoff))
        sim.set_evaluator(LJCut(0.0104, 3.4, cutoff))
        sim.run(argon_frame, 5)
        energy = float(argon_frame.meta["energy"])
        assert np.isfinite(energy)

    @needs("ATV_BUILD_MD")
    def test_md_cuda_device_raises_value_error(self) -> None:
        """MD(device="cuda") raises ValueError naming CUDA."""
        from atomiverse.md import MD

        if hasattr(_cpp, "_CudaMD"):
            assert MD(dt=0.001, device="cuda").device == "cuda"
        else:
            with pytest.raises(ValueError, match="(?i)cuda"):
                MD(dt=0.001, device="cuda")

    @needs("ATV_BUILD_MD")
    def test_cuda_md_binding_does_not_need_semiempirical(self) -> None:
        """A CUDA build with MD binds _CudaMD whatever else it builds: the
        NDDO solvers are one client of the CUDA drivers, not their gate.
        The configured flags come from the wheel's _build_info.json, not
        from probing the binding under test."""
        from atomiverse.cli.status import _installed_build_info_path

        info = _installed_build_info_path()
        if not info.is_file():
            pytest.skip("no _build_info.json (not an installed native wheel)")
        defines = json.loads(info.read_text(encoding="utf-8"))["defines"]
        if defines.get("ATV_BUILD_CUDA") != "ON":
            pytest.skip("needs ATV_BUILD_CUDA")
        assert hasattr(_cpp, "_CudaMD")

    @needs("ATV_BUILD_MINIMIZER")
    def test_minimize_cuda_device_raises_value_error(self) -> None:
        """Minimize(device="cuda") fails loud while GPU work is deferred."""
        from atomiverse.minimizer import Minimize

        if hasattr(_cpp, "_CudaMinimize"):
            assert Minimize(device="cuda").device == "cuda"
        else:
            with pytest.raises(ValueError, match="(?i)gpu|cuda"):
                Minimize(device="cuda")

    @needs("ATV_BUILD_SEMIEMPIRICAL")
    def test_single_point_cuda_device_raises_before_compute(
        self, argon_frame: "molpy.Frame"
    ) -> None:
        """single_point(..., device="cuda") raises ValueError BEFORE any
        compute: the argon frame (type=0) would itself fail AM1 evaluation
        with RuntimeError, so getting ValueError proves the device check
        precedes the calculation."""
        from atomiverse.driver import single_point
        from atomiverse.semiempirical import AM1

        with pytest.raises(ValueError, match="(?i)cuda"):
            single_point(argon_frame, AM1(), device="cuda")


# ── A module the extension was built without fails naming its flag ──

#: One top-level name per product module.
_DOMAIN_NAMES: dict[str, str] = {
    "PairLJCut": "ATV_BUILD_POTENTIALS",
    "MD": "ATV_BUILD_MD",
    "Minimize": "ATV_BUILD_MINIMIZER",
    "EigenvectorFollowing": "ATV_BUILD_PATH",
    "Irc": "ATV_BUILD_PATH",
    "MECP": "ATV_BUILD_PATH",
    "NEB": "ATV_BUILD_PATH",
    "StringMethod": "ATV_BUILD_PATH",
    "MC": "ATV_BUILD_MC",
    "Hessian": "ATV_BUILD_VIB",
    "StaticProblem": "ATV_BUILD_FEM",
    "AM1": "ATV_BUILD_SEMIEMPIRICAL",
    "RHF": "ATV_BUILD_HF",
    "GpwDft": "ATV_BUILD_GPW",
    "PW": "ATV_BUILD_PW",
    "KSpacePME": "ATV_BUILD_KSPACE",
    # Names that need a flag of their own beside their deep module's.
    **{name: row[2] for name, row in PUBLIC_NAMES.items() if len(row) > 2},
}


def _absent(*flags: str) -> pytest.MarkDecorator:
    """Run only on an extension that is present but lacks ``flags``."""
    return pytest.mark.skipif(
        not extension_available() or built(*flags),
        reason="needs an extension built without " + " and ".join(flags),
    )


class TestMissingDomain:
    @pytest.mark.parametrize(
        "module_name",
        [
            pytest.param(m, marks=_absent(*_MODULE_FLAGS[m]))
            for m in _DEEP_MODULES
            if _MODULE_FLAGS[m]
        ],
    )
    def test_deep_module_import_names_flag(self, module_name: str) -> None:
        """Importing a deep module of an absent domain raises
        MissingDomainError, an ImportError, naming the flag to turn on."""
        (flag,) = _MODULE_FLAGS[module_name]
        with pytest.raises(MissingDomainError, match=flag) as info:
            importlib.import_module(module_name)
        assert isinstance(info.value, ImportError)

    @pytest.mark.parametrize(
        "name",
        [pytest.param(n, marks=_absent(f)) for n, f in _DOMAIN_NAMES.items()],
    )
    def test_top_level_name_names_flag(self, name: str) -> None:
        """A top-level name of an absent domain is a missing attribute whose
        message names the flag, so hasattr is False and star import skips it."""
        with pytest.raises(AttributeError, match=_DOMAIN_NAMES[name]):
            getattr(av, name)
        assert not hasattr(av, name)
        assert name not in av.__all__

    @_absent("ATV_BUILD_SEMIEMPIRICAL")
    def test_single_point_without_evaluate_names_flag(self) -> None:
        """driver imports on any build; single_point of a component evaluator
        on an extension without am1 raises TypeError naming its flag."""
        from atomiverse.driver import single_point

        with pytest.raises(TypeError, match="ATV_BUILD_SEMIEMPIRICAL"):
            single_point(None, object())
