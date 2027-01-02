"""Driver entry points — one-shot evaluations that need no loop of their own.

Canonical deep path: ``atomiverse.driver.single_point``; top-level
``atomiverse.single_point`` is the same function. Its C++ counterpart is
``cpu::single_point`` (``cpu/evaluate/single_point.h``), the helper that
runs one pass of the ``Evaluate`` driver preset.
"""

from atomiverse._binding import _cpp, backend_type, has_domain, require_cpp
from atomiverse._units import resolve as _resolve_units


def single_point(frame: object, evaluator: object, device: str = "cpu") -> None:
    """Compute the energy of one fixed geometry — a *single point*, as
    opposed to a trajectory or an optimization.

    For a method with ``calc_energy(frame)`` this calls that method directly. The energy
    goes to the frame's typed ``meta`` map in run units, charge-capable
    methods write the atom charges, and force columns are neither created nor
    changed. Where available, ``calc_forces(frame)`` gives forces. The evaluator is
    borrowed; read its ``last_*()`` methods afterwards for further results.

    For terms that require a neighbor list, including CPU OBC solvents,
    use ``Evaluate.set_neighbor`` and ``Evaluate.run`` directly.
    A force-field component goes through one ``Evaluate`` pass,
    which writes energy and forces, and it rejects the MPI launcher when no
    task payload can represent it. Under the launcher AM1 runs as an MPI task.

    Parameters
    ----------
    frame : molpy.Frame
        System state, updated in place in the run's units.
    evaluator : method or evaluator component
        A method with ``calc_energy(frame)``, or a native evaluator Component.
    device : str, optional
        Execution backend, ``"cpu"`` or ``"cuda"``. The method must use
        the same backend; unavailable bindings fail before compute.

    Raises
    ------
    ValueError
        If the requested backend is unavailable or mismatched, if the method's
        ``n_alpha + n_beta`` does not equal this frame's electron count, or if
        an NDDO method (AM1/RM1/MNDO/PM3) finds atoms closer than 0.6 x their
        covalent-radius sum (the message names the pairs).
    TypeError
        If *evaluator* has neither a public run entry nor a native Component.
    RuntimeError
        If the frame is missing a required column or carries a wrong dtype.
    """
    if device not in ("cpu", "cuda"):
        raise ValueError(f"Unknown device {device!r}; expected 'cpu' or 'cuda'")
    require_cpp()
    method_device = getattr(evaluator, "device", "cpu")
    if method_device != device:
        raise ValueError(f"Method device={method_device!r} does not match requested device={device!r}")
    run = getattr(evaluator, "calc_energy", None)
    if callable(run):
        run(frame)
        return
    if has_domain("potentials") and isinstance(evaluator, (_cpp.GbObc1, _cpp.GbObc2)):
        for key in ("charge", "type_id"):
            if key not in frame["atoms"]:
                raise RuntimeError(f"{type(evaluator).__name__} requires a {key} column in frame['atoms']")
        raise RuntimeError("OBC requires a neighbor list. Use Evaluate.set_neighbor before Evaluate.run.")
    if device == "cuda" or (has_domain("potentials") and isinstance(evaluator, _cpp.PbSphere)):
        evaluation = Evaluate(device=device, units=_cpp._frame_run_style(frame))
        evaluation.set_evaluator(evaluator)
        evaluation.run(frame)
        return
    if isinstance(evaluator, _cpp._Component):
        _cpp._single_point_component(frame, evaluator)
    else:
        hint = (
            ""
            if has_domain("am1")
            else "; the NDDO evaluators (AM1, RM1, MNDO, PM3) need an extension built with ATV_BUILD_SEMIEMPIRICAL"
        )
        raise TypeError(
            f"single_point cannot run {type(evaluator).__name__}: "
            "expected a method with calc_energy(frame) or an evaluator component" + hint
        )


class Evaluate:
    """One native energy, force or charge evaluation with owned terms or borrowed methods.

    ``units`` is the run's unit style (see
    :class:`atomiverse.md.MD`); default :func:`atomiverse.units.units_style`.
    """

    def __init__(self, device: str = "cpu", units: str | None = None) -> None:
        self._device = device
        self._gasteiger = None
        self._qeq = None
        self._has_terms = False
        self._has_group_observer = False
        self._multipole_source = None
        self._harmonic_only = False
        self._work_cache = None
        self._charge_source: str | None = None
        self._oniom = None
        self._has_lj = False
        self._has_coul_cut = False
        self._cpp = backend_type(device, "_Evaluate", "_CudaEvaluate")()
        self._cpp.set_units(_resolve_units(units))
        self._built = False

    @property
    def device(self) -> str:
        """Backend of this driver, ``"cpu"`` or ``"cuda"``."""
        return self._device

    def set_units(self, style: str):
        """Set the unit style of this run (before the first ``run``)."""
        self._cpp.set_units(style)
        # The style's defaults (neighbor skin, …) are applied at build.
        self._built = False
        return self

    @property
    def units_style(self) -> str:
        """Unit style of this run."""
        return self._cpp.units_style

    def set_evaluator(self, method: object, *, multipoles: bool = False, per_atom: bool = False):
        """Mount a method and select optional Frame outputs.

        With KSpaceEwald on a local 3D cell, per_atom=True writes ewald_energy
        and six extensive ewald_virial_* columns in the Frame's energy unit.
        A metal run on a real Frame returns all seven in kcal/mol.
        Each run clears earlier Ewald columns before input validation.

        One all-electron RHF may publish dipole (x, y, z), traceless quadrupole
        (xx, xy, xz, yy, yz, zz) and multipole_origin in Frame metadata.
        The origin is the nuclear charge centre. All values use run units.

        Mount QEq alone to replace only atoms.charge using the driver units.
        Read the constrained objective from the method's qeq_energy.

        Register QmmmOniom at most once. Combining it with
        atv.potentials.pair.LJCut, LJCutCoulLong, LJDipoleCut or LJSFDipoleSF raises
        ValueError in either order. Disabling ONIOM Coulomb allows a
        separate CoulCut but leaves the LJ conflict in place.
        """
        # A classical parameter mirror has no device. A borrowed electronic
        # method does, and it has to match this driver.
        method_device = getattr(method, "device", None)
        if method_device is not None and method_device != self.device:
            raise ValueError("Evaluator and driver must use the same device")
        if self._gasteiger is not None:
            raise ValueError("Gasteiger requires a separate Evaluate pass")
        if self._qeq is not None:
            raise ValueError("QEq requires a separate Evaluate pass")
        if per_atom and (
            multipoles
            or self.device != "cpu"
            or not has_domain("potentials")
            or not isinstance(method, _cpp.KSpaceEwald)
        ):
            raise ValueError("per_atom requires a CPU KSpaceEwald evaluator without multipoles")
        if multipoles:
            if self._multipole_source is not None:
                raise ValueError("Only one multipole source is allowed")
            if self.device != "cpu" or not has_domain("hf") or not isinstance(method, _cpp.RHF):
                raise ValueError("Multipoles require a CPU RHF evaluator")
            self._cpp.set_rhf_multipoles(method)
            self._multipole_source = method
        elif has_domain("md") and isinstance(method, backend_type(self.device, "QEq", "_CudaQEq")):
            if self._has_terms:
                raise ValueError("QEq requires a separate Evaluate pass")
            self._qeq = method
            self._built = False
            return self
        elif has_domain("am1"):
            from atomiverse.semiempirical.gasteiger import GasteigerCharges

            if isinstance(method, GasteigerCharges):
                if self._has_terms:
                    raise ValueError("Gasteiger requires a separate Evaluate pass")
                self._cpp.set_gasteiger()
                self._gasteiger = method
                self._built = False
                return self
        check_low = self.device == "cpu" and hasattr(_cpp, "QmmmOniom")
        if check_low:
            oniom = isinstance(method, _cpp.QmmmOniom)
            lj = isinstance(
                method, (_cpp.PairLJCut, _cpp.PairLJCutCoulLong, _cpp.PairLJDipoleCut, _cpp.PairLJSFDipoleSF)
            )
            coul = isinstance(method, _cpp.PairCoulCut)
            if oniom and self._oniom is not None:
                raise ValueError("Register QmmmOniom only once")
            if (oniom and (self._has_lj or (method.with_coulomb and self._has_coul_cut))) or (
                self._oniom is not None and (lj or (coul and self._oniom.with_coulomb))
            ):
                raise ValueError("QmmmOniom already owns this low interaction")
        if per_atom:
            self._cpp.set_evaluator(method, per_atom=True)
        elif not multipoles:
            self._cpp.set_evaluator(method)
        if check_low:
            self._has_lj |= lj
            self._has_coul_cut |= coul
            if oniom:
                self._oniom = method
                if method.with_coulomb:
                    self._charge_source = "QmmmOniom"
        self._harmonic_only = (
            has_domain("potentials")
            and isinstance(method, _cpp.BondHarmonic)
            and (not self._has_terms or self._harmonic_only)
        )
        if self._harmonic_only:
            self._spring_revision = object()
        self._work_cache = None
        self._has_terms = True
        if (
            self.device == "cpu"
            and self._charge_source is None
            and (
                (
                    has_domain("potentials")
                    and isinstance(
                        method,
                        (
                            _cpp.PairLJCutCoulLong,
                            _cpp.PairLJDipoleCut,
                            _cpp.PairLJSFDipoleSF,
                            _cpp.PairLJCutTip4pCut,
                            _cpp.PairLJCutTip4pLong,
                            _cpp.PairCoulCut,
                            _cpp.CoulLong,
                        ),
                    )
                )
                or (
                    has_domain("kspace") and isinstance(method, (_cpp.KSpacePME, _cpp.KSpacePPPM, _cpp.KSpacePPPMTip4p))
                )
                or (has_domain("md") and isinstance(method, _cpp.FixEfield))
            )
        ):
            self._charge_source = type(method).__name__
        self._built = False
        return self

    def set_observer(self, observer: object):
        """Measure a group interaction alongside evaluators or on its own.

        Register at most one EwaldGroupGroup per driver and install a
        covering NeighborList. The observer writes ``ewald_group_energy``
        and ``ewald_group_force`` to Frame metadata. Each run clears both
        keys before input validation, so they remain absent if validation
        fails. Save any values you need before rerunning.
        """
        if getattr(observer, "device", None) != self.device:
            raise ValueError("Observer and driver must use the same device")
        if self._qeq is not None or self._gasteiger is not None:
            raise ValueError("Charge equilibration requires a separate Evaluate pass")
        if self._has_group_observer:
            raise ValueError("Register EwaldGroupGroup only once")
        self._cpp.set_observer(observer)
        self._has_group_observer = True
        self._has_terms = True
        self._harmonic_only = False
        self._work_cache = None
        self._built = False
        return self

    def set_neighbor(self, component: object):
        """Install the neighbor list for short-range interactions.

        For StillingerWeber, use the table's neighbor_cutoff in angstrom
        and specify the skin separately. Evaluate keeps input row order
        so that forces stay aligned with species and topology.
        """
        self._cpp.set_neighbor(component)
        self._built = False
        return self

    def build(self) -> None:
        if self._qeq is None:
            self._cpp.build()
        self._built = True

    def run(self, frame: object) -> None:
        """Evaluate the mounted methods on *frame*.

        On CPU the returned rows keep their input order across neighbor
        sorting. Tags, forces and charges stay aligned with input types,
        species, masses and topology when the frame is reused.

        A local soft pair belongs to one driver at a time. Change its
        ``lambda_`` between runs without registering it again. Read
        ``dU_dlambda()`` after a successful run, before changing the
        coupling, starting another run or releasing the driver.
        """
        try:
            self._prepare_frame(frame)
            if self._qeq is not None:
                self._qeq.run(frame, units=self.units_style)
            elif self._gasteiger is not None:
                self._gasteiger._evaluate(self._cpp, frame)
            else:
                self._cpp.run(frame)
        except Exception:
            # Frame import and writeback can fail outside the native evaluation.
            self._cpp._invalidate_results()
            raise

    def _prepare_frame(self, frame: object) -> None:
        import molpy

        # Leave capsule-only objects to the bridge for validation.
        if has_domain("potentials") and isinstance(frame, molpy.Frame) and "atoms" in frame:
            atoms = frame["atoms"]
            for key in _cpp._ewald_columns:
                if key in atoms:
                    del atoms[key]
        if self._has_group_observer:
            for key in ("ewald_group_energy", "ewald_group_force"):
                if key in frame.meta:
                    del frame.meta[key]
        if self._multipole_source is not None:
            # A failed solve or a not-ready observer must leave no stale result.
            for key in ("dipole", "quadrupole", "multipole_origin"):
                if key in frame.meta:
                    del frame.meta[key]
            if self._multipole_source.ghost_atoms:
                raise ValueError("Multipoles require all-electron RHF without ghost atoms")
            if self._multipole_source.ecp:
                raise ValueError("Multipoles require all-electron RHF without ECPs")
        if not self._built:
            self.build()
        if self._charge_source and "charge" not in frame["atoms"]:
            raise RuntimeError(f"{self._charge_source} requires a charge column in frame['atoms']")


__all__ = ["Evaluate", "single_point"]
