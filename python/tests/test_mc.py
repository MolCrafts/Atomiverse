"""Monte Carlo Python surface tests.

Binds the claimed atomic-fluid MC domain — canonical NVT (``MC``),
isothermal-isobaric (``NptMC``) and grand-canonical μVT (``GCMC``) — through
``atomiverse.montecarlo``, with the same categorical-setter handle shape as
MD (``set_evaluator`` / ``set_neighbor`` / ``set_mover`` / ``run``).

This file asserts what a *binding* can break: the parameters are checked,
the statistics are per-verb and cumulative across ``run()`` calls, the results
are written back into the molpy Frame (positions, box, topology and — for
μVT — a rebuilt ``atoms`` block at the new N), and the build gates fail loud.
The moves themselves are proven in ``tests/cpu/montecarlo``, the laws of the
ensembles are rows of ``regressions/test_ensemble.py``.

Units: temperature [K]; pressure [eV/Å³] (LAMMPS sign, positive =
compressive); μ [eV]; mass [amu]; lengths [Å]; volumes [Å³]; energies [eV].
"""

from __future__ import annotations

import math

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MC", "ATV_BUILD_POTENTIALS")

from atomiverse._binding import _cpp
from atomiverse.montecarlo import (
    GCMC,
    KMC,
    MC,
    InsertDeleteMove,
    LinearEventSelector,
    MoveSelector,
    NptMC,
    StateTransitions,
    TranslateMove,
    VolumeMove,
)
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut

# ── Argon-flavoured LJ ──

_EPS_EV: float = 120.0  # ε/k_B = 120 K; the samplers run in style lj, boltz = 1
_SIGMA_A: float = 3.4  # [Å]
_MASS_AMU: float = 39.948  # argon [amu]
_Z_ARGON: int = 18  # atomic number stamped on μVT insertions

#: Supercritical vapour, T* = T k_B/ε = 1.5 — no phase boundary anywhere near it.
_T_MC_K: float = 1.5 * 120.0  # 180 K

# ── NVT case: the conftest Ar lattice at sigma spacing ──────────────

#: The conftest lattice spacing IS σ, so the cutoff is taken at σ too: the
#: sampled potential is then the purely repulsive core (u(σ) = 0, and
#: PairLJCut is cut-AND-shifted so the shift is zero here). A perfect
#: lattice therefore starts at E = 0 with no overlap, and every trial that
#: pushes a pair inside σ costs energy — which is what makes the
#: acceptance ratio land strictly inside (0, 1).
_NVT_CUTOFF_A: float = 3.4
_NVT_SKIN_A: float = 1.0
#: 27 atoms → side 3 → L = 10.2 Å, so cutoff + skin = 4.4 < L/2 = 5.1.
_NVT_N_ATOMS: int = 27
_NVT_DELTA_A: float = 0.3  # displacement half-width [Å]
_NVT_TRIALS: int = 300
_NVT_SEED: int = 42
_NVT_T_K: float = 300.0

#: frame.meta['energy'] and the handle's own bookkeeping are both AccReal
#: (double) on either side of the molpy boundary — no narrowing, so the
#: exact-energy tier applies (same reasoning as test_semiempirical.py:127).
_TOL_ENERGY_EV: float = 1.0e-10

# ── NPT case ────────────────────────────────────────────────────────

_NPT_N_ATOMS: int = 125  # 5³ — a clean simple-cubic lattice
_NPT_RHO_RED: float = 0.6  # ρσ³ — a compressed fluid, so displacements
#                            are rejected often enough that the cumulative
#                            acceptance can never reach 1.0
_NPT_CUTOFF_A: float = 2.0 * _SIGMA_A  # 6.8 Å
_NPT_SKIN_A: float = 1.0
#: P* = Pσ³/ε. Well below the fluid's own pressure at ρ* = 0.6, T* = 1.5,
#: so the box EXPANDS monotonically: the minimum-image margin
#: (cutoff + skin = 7.8 Å vs L/2 = 10.08 Å at the start) only grows.
_NPT_P_RED: float = 0.05
_NPT_DELTA_A: float = 1.0  # displacement half-width [Å]
_NPT_DV_MAX_A3: float = 400.0  # volume half-width [Å³], ≈ 5% of V₀
_NPT_SEED: int = 1337

# ── μVT (GCMC) case ─────────────────────────────────────────────────

_GCMC_CUTOFF_A: float = 2.5 * _SIGMA_A  # 8.5 Å — the regression's cutoff
_GCMC_SKIN_A: float = 1.0
#: L = 6σ = 20.4 Å (the regression's 12σ box shrunk to keep the chain
#: cheap). cutoff + skin = 9.5 < L/2 = 10.2, so minimum image holds.
_GCMC_BOX_A: float = 6.0 * _SIGMA_A
#: μ = kT·ln(z·Λ³) in style lj (h = k = mvv2e = 1) at T = 180, m = 39.948,
#: zσ³ = 0.05, σ = 3.4: Λ = 1/√(2π m T). ⟨N⟩ is about zV = 10.8, so an empty
#: cell has probability 2e-5.
_GCMC_MU_EV: float = -4094.0419242493808

#: 8 atoms on a 2³ sub-lattice: every pair is 10.2 Å apart, beyond the 8.5 Å
#: cutoff, so E₀ = 0 exactly — no overlap can freeze the chain with a NaN
#: ΔE. 8 is BELOW ⟨N⟩ ≈ 11, so the chain must climb to the answer.
_GCMC_N_START: int = 8
_GCMC_SEED: int = 97


# ── Helpers ─────────────────────────────────────────────────────────


def _cubic_lattice_frame(n_atoms: int, box_len: float) -> molpy.Frame:
    """Simple-cubic Ar ``molpy.Frame``: *n_atoms* rows in a cubic cell.

    A lattice start (never a random one) is deliberate: random placement can overlap
    two atoms, and an infinite initial energy freezes the Markov chain with
    a NaN ΔE forever.

    @param n_atoms Number of Ar atoms to place.
    @param box_len Cubic cell edge [Å].
    @return A molpy.Frame carrying x/y/z [Å], mass [amu] and atomic_number.
    """
    # Smallest side with side³ >= n_atoms, by integer search: floating cube
    # roots land on either side of an exact cube (math.cbrt(27) is
    # 3.0000000000000004, whose ceil is 4) and would silently thin the
    # lattice out.
    side = 1
    while side**3 < n_atoms:
        side += 1
    spacing = box_len / side
    coords = np.empty((n_atoms, 3), dtype=np.float64)
    for i in range(n_atoms):
        coords[i, 0] = (i % side + 0.5) * spacing
        coords[i, 1] = ((i // side) % side + 0.5) * spacing
        coords[i, 2] = (i // (side * side) + 0.5) * spacing
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    atoms.insert("x", np.ascontiguousarray(coords[:, 0]))
    atoms.insert("y", np.ascontiguousarray(coords[:, 1]))
    atoms.insert("z", np.ascontiguousarray(coords[:, 2]))
    atoms.insert("mass", np.full(n_atoms, _MASS_AMU, dtype=np.float64))
    atoms.insert("atomic_number", np.full(n_atoms, _Z_ARGON, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(box_len)
    return frame


def _lj(cutoff: float) -> LJCut:
    """The argon LJ pair style at *cutoff* [Å]."""
    return LJCut(_EPS_EV, _SIGMA_A, cutoff)


def test_kmc_device_selection(monkeypatch):
    assert issubclass(KMC, MC)
    assert isinstance(KMC(17, "real", device="cpu"), KMC)
    with pytest.raises(ValueError, match="Unknown device"):
        KMC(device="invalid")
    monkeypatch.delattr(_cpp, "_CudaKMC", raising=False)
    with pytest.raises(ValueError, match="CUDA binding _CudaKMC is unavailable"):
        KMC(device="cuda")


@pytest.mark.parametrize("rate", [-1.0, math.inf, math.nan])
def test_kmc_rejects_invalid_rates(rate):
    with pytest.raises(ValueError, match="finite, nonnegative rates"):
        StateTransitions([(0, 1, rate)])


@pytest.mark.parametrize("forces", [{}, {"fx": 1.0, "fy": -2.0, "fz": 3.0}])
def test_kmc_zero_events_preserves_spectator_forces(forces):
    frame = _cubic_lattice_frame(1, 20.0)
    frame.meta["kmc_state"] = 0
    atoms = frame["atoms"].copy()
    for key, value in forces.items():
        atoms.insert(key, np.array([value]))
    frame["atoms"] = atoms
    driver = KMC(seed=17, units="lj")
    driver.set_event(StateTransitions([(0, 1, 2.0)]))
    driver.set_selector(LinearEventSelector())
    assert driver.run(frame, n_events=0) == 0
    atoms = frame["atoms"]
    assert {"fx", "fy", "fz"}.intersection(atoms.keys()) == forces.keys()
    for key, value in forces.items():
        np.testing.assert_array_equal(atoms[key], [value])


def test_kmc_inherits_mc_run_and_stops_at_an_absorbing_state():
    frame = _cubic_lattice_frame(1, 20.0)
    frame.meta["kmc_state"] = 0
    driver = KMC(seed=17)
    assert isinstance(driver, MC)
    assert not hasattr(MC, "set_event")
    driver.set_event(StateTransitions([(0, 1, 2.0), (1, 2, 3.0)]))

    with pytest.raises(RuntimeError, match="set_selector"):
        driver.run(frame, 1)
    driver.set_selector(LinearEventSelector())
    assert driver.run(frame, n_events=1) == 1
    assert frame.meta["kmc_state"] == 1
    assert frame.meta["kmc_event_id"] == 0
    assert not frame.meta["kmc_has_displacement"]
    assert frame.meta["kmc_waiting_time_ps"] == frame.meta["kmc_time_ps"]
    first_event_time = frame.meta["kmc_time_ps"]
    assert first_event_time > 0.0
    assert driver.run(frame, 100) == 1
    assert frame.meta["kmc_state"] == 2
    assert frame.meta["kmc_event_id"] == 1
    assert frame.meta["kmc_time_ps"] > first_event_time
    final_time = frame.meta["kmc_time_ps"]
    assert driver.run(frame, 100) == 0
    assert frame.meta["kmc_time_ps"] == final_time
    for statistic in (driver.attempts, driver.accepts, driver.acceptance_ratio):
        with pytest.raises(RuntimeError, match="Trial statistics"):
            statistic()

    full_frame = _cubic_lattice_frame(1, 20.0)
    full_frame.meta["kmc_state"] = 0
    full_frame.meta["units_style"] = "real"
    full = KMC(seed=17, device="cpu")
    full.set_units("real")
    full.set_event(StateTransitions([(0, 1, 2.0), (1, 2, 3.0)]))
    full.set_selector(LinearEventSelector())
    assert full.run(full_frame, 100) == 2
    assert full_frame.meta["kmc_time_ps"] == final_time


@pytest.fixture(params=["cpu", "cuda"] if hasattr(_cpp, "_CudaKMC") else ["cpu"])
def kmc_device(request):
    return request.param


def test_kmc_continues_competing_clocks_across_run_boundaries(kmc_device):
    edges = [(x, (x + i) % 4, k) for x in range(4) for i, k in enumerate((1, 0, 3), 1)]
    keys = ("kmc_state", "kmc_event_id", "kmc_waiting_time_ps", "kmc_time_ps")

    def history(budgets):
        frame = _cubic_lattice_frame(1, 20.0)
        frame.meta["kmc_state"] = 0
        driver = KMC(seed=17011, device=kmc_device)
        driver.set_event(StateTransitions(edges))
        driver.set_selector(LinearEventSelector())
        assert sum(driver.run(frame, n_events=n) for n in budgets) == 257
        last = tuple(frame.meta[key] for key in keys)
        assert driver.run(frame, n_events=1) == 1
        return last, tuple(frame.meta[key] for key in keys)

    whole = history([257])
    assert history([13, 71, 173]) == whole
    assert history([1] * 257) == whole


@pytest.mark.parametrize("initial", [0, 1])
def test_kmc_stops_at_explicit_zero_rates(initial, kmc_device):
    frame = _cubic_lattice_frame(1, 20.0)
    frame.meta["kmc_state"] = initial
    driver = KMC(seed=17, device=kmc_device)
    driver.set_event(StateTransitions([(0, 1, 2.0), (1, 0, 0.0), (1, 2, 0.0)]))
    driver.set_selector(LinearEventSelector())
    assert driver.run(frame, n_events=10) == 1 - initial
    assert frame.meta["kmc_state"] == 1
    clock = frame.meta["kmc_time_ps"]
    assert clock == 0.0 if initial == 1 else clock > 0.0
    assert driver.run(frame, n_events=10) == 0
    assert frame.meta["kmc_state"] == 1
    assert frame.meta["kmc_time_ps"] == clock


def test_kmc_distinguishes_unknown_labels_from_isolated_states(kmc_device):
    frame = _cubic_lattice_frame(1, 20.0)
    frame.meta["kmc_state"] = 99
    driver = KMC(seed=17, device=kmc_device)
    driver.set_event(StateTransitions([(0, 1, 2.0)], states=[2]))
    driver.set_selector(LinearEventSelector())
    with pytest.raises(ValueError, match="unknown kmc_state"):
        driver.run(frame, n_events=1)

    frame.meta["kmc_state"] = 2
    frame.meta["kmc_time"] = 1.5
    isolated = KMC(seed=17, device=kmc_device)
    isolated.set_event(StateTransitions([], states=[2]))
    isolated.set_selector(LinearEventSelector())
    assert isolated.run(frame, n_events=1) == 0
    assert frame.meta["kmc_time_ps"] == 1.5


# ── 1. Construction ─────────────────────────────────────────────────


def test_move_selector_chains_and_returns_self() -> None:
    """``add`` returns the selector so mixed ensembles read as one
    expression (the C++ ref-qualified chaining contract)."""
    selector = MoveSelector()
    assert selector.add(TranslateMove(_NVT_DELTA_A), 0.5) is selector


@pytest.mark.parametrize(
    "build, message",
    [
        (lambda: MC(0.0, _NVT_SEED), "temperature must be"),
        (lambda: NptMC(0.0, 1.0e-5, _NPT_SEED), "temperature must be"),
        (lambda: GCMC(0.0, _GCMC_MU_EV, _MASS_AMU, _GCMC_SEED), "temperature must be"),
        (lambda: GCMC(_T_MC_K, _GCMC_MU_EV, 0.0, _GCMC_SEED), "mass must be"),
        (lambda: TranslateMove(-0.3), "delta must be"),
        (lambda: VolumeMove(0.0), "dv_max must be"),
        (lambda: InsertDeleteMove(1, _Z_ARGON, 0.0), "mass must be"),
    ],
)
def test_constructor_rejects_invalid_parameter(build, message) -> None:
    with pytest.raises(ValueError, match=message):
        build()


# ── 2. Canonical (NVT) sampling ─────────────────────────────────────


def _nvt_handle() -> MC:
    """NVT Metropolis on the conftest Ar lattice, ready to ``run``."""
    sim = MC(_NVT_T_K, _NVT_SEED)
    sim.set_evaluator(_lj(_NVT_CUTOFF_A))
    sim.set_neighbor(NeighborList(_NVT_CUTOFF_A, _NVT_SKIN_A))
    sim.set_mover(TranslateMove(_NVT_DELTA_A))
    return sim


class TestNvtMc:
    """Canonical Metropolis on the conftest Ar lattice, enlarged to 27
    atoms so that cutoff + skin stays below L/2."""

    @pytest.fixture
    def n_atoms(self) -> int:
        """Override the conftest default (8) — 27 gives L = 10.2 Å."""
        return _NVT_N_ATOMS

    def test_run_extends_one_chain_and_writes_it_back(self, argon_frame: molpy.Frame) -> None:
        """Consecutive ``run()`` calls on ONE handle extend ONE Markov chain,
        tallied under ``"displace"``. The frame carries its last accepted
        positions and energy."""
        x_before = np.asarray(argon_frame["atoms"]["x"]).copy()
        sim = _nvt_handle()
        sim.run(argon_frame, _NVT_TRIALS // 2)
        first = sim.accepts()
        assert sim.attempts() == _NVT_TRIALS // 2
        sim.run(argon_frame, _NVT_TRIALS // 2)
        assert sim.attempts("displace") == sim.attempts() == _NVT_TRIALS
        assert sim.accepts("displace") == sim.accepts() >= first > 0
        assert sim.attempts("insert") == sim.attempts("delete") == 0
        assert sim.acceptance_ratio() == pytest.approx(sim.accepts() / sim.attempts(), abs=1.0e-12)
        assert sim.n_atoms() == _NVT_N_ATOMS
        assert float(argon_frame.meta["energy"]) == pytest.approx(sim.current_energy(), abs=_TOL_ENERGY_EV)
        assert not np.allclose(x_before, argon_frame["atoms"]["x"])

    def test_zero_trials_republish_chain_after_frame_edit(self, argon_frame: molpy.Frame) -> None:
        sim = _nvt_handle()
        sim.run(argon_frame, 0)
        original = np.array(argon_frame["atoms"]["x"], copy=True)
        argon_frame["atoms"].insert("x", original + 0.25)
        np.testing.assert_array_equal(argon_frame["atoms"]["x"], original + 0.25)
        sim.run(argon_frame, 0)
        np.testing.assert_array_equal(argon_frame["atoms"]["x"], original)
        assert sim.attempts() == sim.accepts() == 0


# ── 3. Isothermal-isobaric (NPT) sampling ───────────────────────────


def _npt_box_length() -> float:
    """Cubic edge [Å] holding ``_NPT_N_ATOMS`` atoms at ρσ³ = ρ*."""
    volume = _NPT_N_ATOMS / _NPT_RHO_RED * _SIGMA_A**3
    return volume ** (1.0 / 3.0)


def _npt_handle() -> NptMC:
    """NPT-MC with a 50/50 translate + volume move mix."""
    pressure = _NPT_P_RED * _EPS_EV / _SIGMA_A**3  # [eV/Å³]
    sim = NptMC(_T_MC_K, pressure, _NPT_SEED)
    sim.set_evaluator(_lj(_NPT_CUTOFF_A))
    sim.set_neighbor(NeighborList(_NPT_CUTOFF_A, _NPT_SKIN_A))
    sim.set_mover(MoveSelector().add(TranslateMove(_NPT_DELTA_A), 0.5).add(VolumeMove(_NPT_DV_MAX_A3), 0.5))
    return sim


@pytest.fixture
def npt_frame() -> molpy.Frame:
    """125 Ar atoms on a 5³ lattice at ρσ³ = 0.6."""
    return _cubic_lattice_frame(_NPT_N_ATOMS, _npt_box_length())


def test_npt_run_continues_accepted_box_and_counts(npt_frame: molpy.Frame) -> None:
    """The volume degree of freedom is sampled and written back, and two runs
    continue one chain. The MoveSelector fires one child per trial."""
    split = _npt_handle()
    whole = _npt_handle()
    reference = _cubic_lattice_frame(_NPT_N_ATOMS, _npt_box_length())
    volume_before = reference.box.volume()
    assert whole.run(reference, 100) == 100
    assert split.run(npt_frame, 40) == 40
    assert split.accepts("box") > 0
    assert npt_frame.box.volume() != pytest.approx(volume_before, rel=1e-12)
    assert npt_frame.box.volume() == pytest.approx(split.current_volume(), rel=1e-10)
    assert split.run(npt_frame, 60) == 60
    assert split.attempts() == split.attempts("displace") + split.attempts("box") == 100
    for verb in ("displace", "box"):
        assert split.attempts(verb) == whole.attempts(verb) > 0
        assert split.accepts(verb) == whole.accepts(verb)
    assert split.current_energy() == whole.current_energy()
    assert npt_frame.box.volume() == pytest.approx(reference.box.volume(), rel=1e-10)


# ── 4. Grand-canonical (μVT) sampling ───────────────────────────────


def _gcmc_handle() -> GCMC:
    """μVT sampler at the pinned μ, 50/50 translate + insert/delete."""
    sim = GCMC(_T_MC_K, _GCMC_MU_EV, _MASS_AMU, _GCMC_SEED)
    sim.set_evaluator(_lj(_GCMC_CUTOFF_A))
    sim.set_neighbor(NeighborList(_GCMC_CUTOFF_A, _GCMC_SKIN_A))
    sim.set_mover(
        MoveSelector().add(TranslateMove(0.4 * _SIGMA_A), 0.5).add(InsertDeleteMove(1, _Z_ARGON, _MASS_AMU), 0.5)
    )
    return sim


@pytest.fixture
def gcmc_frame() -> molpy.Frame:
    """8 well-separated Ar atoms in the 6σ cell — BELOW ⟨N⟩ ≈ 10.8, so the
    chain must climb to the answer and a frozen chain cannot fake a pass."""
    return _cubic_lattice_frame(_GCMC_N_START, _GCMC_BOX_A)


def test_gcmc_atoms_block_rebuilt_at_the_new_population(gcmc_frame: molpy.Frame) -> None:
    """``to_molpy`` rejects a changed row count, so the binding rebuilds the
    molpy ``atoms`` block, with the species that ``InsertDeleteMove`` was given."""
    sim = _gcmc_handle()
    for _ in range(50):
        sim.run(gcmc_frame, 10)
        if sim.n_atoms() > _GCMC_N_START:
            break
    n_now = sim.n_atoms()
    assert n_now > _GCMC_N_START
    atoms = gcmc_frame["atoms"]
    for column in "xyz":
        assert len(np.asarray(atoms[column])) == n_now
    assert np.asarray(atoms["mass"]) == pytest.approx(np.full(n_now, _MASS_AMU), abs=1.0e-6)
    assert float(gcmc_frame.meta["energy"]) == pytest.approx(sim.current_energy(), abs=_TOL_ENERGY_EV)


# ── 5. Build gates ──────────────────────────────────────────────────


class TestMcErrors:
    """A half-configured sampler fails loud, before any trial."""

    @pytest.fixture
    def n_atoms(self) -> int:
        return _NVT_N_ATOMS

    def test_no_mover_raises(self, argon_frame: molpy.Frame) -> None:
        """There is no default trial move — without a Mover the loop has
        nothing to propose."""
        sim = MC(_NVT_T_K, _NVT_SEED)
        sim.set_evaluator(_lj(_NVT_CUTOFF_A))
        sim.set_neighbor(NeighborList(_NVT_CUTOFF_A, _NVT_SKIN_A))
        with pytest.raises(RuntimeError, match=r"(?i)mover"):
            sim.run(argon_frame, 1)

    def test_no_evaluator_raises(self, argon_frame: molpy.Frame) -> None:
        """Metropolis scores an energy; with no energy source there is
        nothing to score."""
        sim = MC(_NVT_T_K, _NVT_SEED)
        sim.set_mover(TranslateMove(_NVT_DELTA_A))
        with pytest.raises(RuntimeError, match="energy source"):
            sim.run(argon_frame, 1)

    def test_pair_evaluator_without_neighbor_raises(self, argon_frame: molpy.Frame) -> None:
        """A pair style is a NeighborConsumer; the error names the setter
        that fixes it."""
        sim = MC(_NVT_T_K, _NVT_SEED)
        sim.set_evaluator(_lj(_NVT_CUTOFF_A))
        sim.set_mover(TranslateMove(_NVT_DELTA_A))
        with pytest.raises(RuntimeError, match="set_neighbor"):
            sim.run(argon_frame, 1)

    def test_unknown_verb_raises(self, argon_frame: molpy.Frame) -> None:
        """The statistics accessors take a verb name, not free text."""
        sim = _nvt_handle()
        sim.run(argon_frame, 1)
        with pytest.raises(ValueError, match="unknown Monte Carlo trial verb"):
            sim.attempts("wiggle")


def _linear_polymer_frame(chains, extra_bonds=()):
    import molpy

    points = np.asarray([point for chain in chains for point in chain], dtype=np.float64)
    atoms = molpy.Block()
    for d, name in enumerate(("x", "y", "z")):
        atoms.insert(name, points[:, d].copy())
    atoms.insert("mass", np.ones(len(points), dtype=np.float64))

    edges = []
    base = 0
    for chain in chains:
        edges.extend((i, i + 1) for i in range(base, base + len(chain) - 1))
        base += len(chain)
    edges.extend(extra_bonds)
    topology = np.asarray(edges, dtype=np.uint32)
    bonds = molpy.Block()
    bonds.insert("atomi", topology[:, 0].copy())
    bonds.insert("atomj", topology[:, 1].copy())
    bonds.insert("type_id", np.zeros(len(edges), dtype=np.uint32))
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame["atoms"] = atoms
    frame["bonds"] = bonds
    frame.box = molpy.Box.cube(30.0)
    return frame


def _rigid_frame():
    frame = _linear_polymer_frame([[(9.5, 4, 4), (0.5, 4, 4)], [(2, 4.25, 4), (2, 5.25, 4)]])
    frame.box = molpy.Box.cube(10.0)
    atoms = frame["atoms"]
    atoms.insert("type_id", np.zeros(4, dtype=np.uint32))
    atoms.insert("tag", np.array([7, 2, 19, 4], dtype=np.int32))
    atoms["mass"][1] = 3
    for key in ("ix", "iy", "iz"):
        atoms.insert(key, np.array([0, int(key == "ix"), 0, 0], dtype=np.int32))
    return frame


def _rigid_lj(epsilon=1.0):
    return LJCut(epsilon, 1.0, 2.5, s12=0, s13=0, s14=0, energy_shift=True)


def _rigid_chain(move, seed, epsilon=1.0, temperature=1.0):
    chain = MC(temperature, seed, units="lj")
    chain.set_mover(move)
    chain.set_neighbor(NeighborList(2.5, 0.3))
    chain.set_evaluator(_rigid_lj(epsilon))
    return chain


@pytest.mark.parametrize("rotate", [False, True])
def test_rigid_mover_belongs_to_one_live_chain(rotate):
    mc = atv.montecarlo
    move = mc.RigidRotateMove(np.pi) if rotate else mc.RigidTranslateMove(1.0)
    first = _rigid_frame()
    other = _rigid_frame()
    other["atoms"]["tag"][:] += 100
    chain = _rigid_chain(move, 11, epsilon=0.0)
    chain.run(first, 0)
    with pytest.raises(RuntimeError, match="already active"):
        _rigid_chain(move, 12, epsilon=0.0).run(other, 0)
    assert chain.run(first, 1) == chain.accepts("displace") == 1
    # One unit bond moved as a body, and its images came back with it.
    atoms = first["atoms"]
    moved = np.column_stack([atoms[k] + 10 * atoms["i" + k] for k in "xyz"])
    start = np.array([(9.5, 4, 4), (10.5, 4, 4), (2, 4.25, 4), (2, 5.25, 4)])
    changed = np.any(moved != start, axis=1).tolist()
    assert changed in ([True, True, False, False], [False, False, True, True])
    np.testing.assert_allclose(np.linalg.norm(moved[1::2] - moved[::2], axis=1), 1, rtol=0, atol=1e-12)
    del chain
    reused = _rigid_chain(move, 12, epsilon=0.0)
    assert reused.run(other, 1) == reused.accepts("displace") == 1


def test_rigid_selector_continues_across_calls():
    def sample(parts):
        mc = atv.montecarlo
        moves = MoveSelector().add(mc.RigidTranslateMove(0.5), 1).add(mc.RigidRotateMove(np.pi), 1)
        chain = _rigid_chain(moves, 23)
        frame = _rigid_frame()
        for n in parts:
            chain.run(frame, n)
        assert chain.attempts() == chain.attempts("displace") == sum(parts)
        return frame, chain.accepts()

    split, accepted = sample([0, 9, 11])
    whole, expected = sample([20])
    assert accepted == expected
    assert split.meta["energy"] == whole.meta["energy"]
    for key in ("x", "y", "z", "ix", "iy", "iz"):
        np.testing.assert_array_equal(split["atoms"][key], whole["atoms"][key])


def _rotation_frame(s):
    points = np.array([[4, 4, 4], [5, 4, 4], [5, 5, 4 + s], [6, 5, 4], [6, 6, 4], [6, 6, 5], [7, 6, 5], [7, 7, 5]])
    frame = _linear_polymer_frame([points, points + 10])
    frame["atoms"].insert("group_mask", np.array([1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2], dtype=np.uint64))
    frame["atoms"].insert("tag", np.arange(16, dtype=np.int32))
    for axis in "xyz":
        frame["atoms"].insert("i" + axis, np.zeros(16, dtype=np.int32))
    return frame


def test_interphase_reports_counts_and_moves_the_loop():
    # SymPy 1.14.0. s=1/8 turns by -2 atan(s), rank 7 of 10. The draw 0.606
    # accepts at ratio 71/44 and delta U = -2 s / (3 sqrt(1 + s²)).
    s = 0.125
    frame = _rotation_frame(s)
    angle = molpy.Block()
    for key, index in zip(("atomi", "atomj", "atomk", "type_id"), (2, 1, 6, 0), strict=True):
        angle.insert(key, np.array([index], dtype=np.uint32))
    frame["angles"] = angle
    move = atv.montecarlo.InterphaseRotationMove(max_angle=1.0678253770727746)
    mc = MC(1.0, 96, units="lj")
    mc.set_mover(move)
    mc.set_evaluator(atv.potentials.angle.Cosine([1.0]))
    mc.run(frame, 0)
    assert (move.loop_count, move.tie_count) == (1, 1)
    assert move.log_proposal_ratio is None
    expected = np.column_stack([frame["atoms"][key] for key in "xyz"])
    expected[2, 2] -= 2 * s
    old = mc.current_energy()
    assert mc.run(frame, 1) == mc.accepts("displace") == 1
    assert (move.forward_count, move.reverse_count) == (10, 8)
    assert math.exp(move.log_proposal_ratio) == pytest.approx(71 / 44, rel=1e-8)
    assert mc.current_energy() - old == pytest.approx(-2 * s / (3 * math.sqrt(1 + s * s)), rel=1e-8)
    actual = np.column_stack([frame["atoms"][key] for key in "xyz"])
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)


def test_interphase_max_angle_is_read_only():
    move = atv.montecarlo.InterphaseRotationMove(max_angle=0.35)
    assert move.max_angle == 0.35
    with pytest.raises(AttributeError):
        move.max_angle = 0.5


def test_interphase_rejects_a_second_live_sampler():
    move = atv.montecarlo.InterphaseRotationMove(1.0678253770727746)
    first = MC(1.0, 96, units="lj")
    second = MC(1.0, 96, units="lj")
    for sampler in (first, second):
        sampler.set_mover(move)
        sampler.set_evaluator(atv.potentials.bond.Harmonic([0.75], [1.0]))
    frame = _rotation_frame(0.125)
    other = _rotation_frame(0.125)
    other["atoms"]["group_mask"][-2:] = 1
    first.run(frame, 1)
    assert (move.forward_count, move.reverse_count) == (10, 8)
    with pytest.raises(RuntimeError, match="already active"):
        second.run(other, 0)
    assert (move.loop_count, move.tie_count) == (1, 1)
    assert (move.forward_count, move.reverse_count) == (10, 8)
    assert first.run(frame, 1) == 1
    assert first.attempts() == 2
    del first
    second.run(other, 0)
    assert (move.loop_count, move.tie_count) == (2, 0)


def test_interphase_empty_trial_clears_diagnostics():
    # Seed 2 drives pi/2, putting P2 beyond the sum of the two fixed two-bond distances to P6 via P4.
    limit = 0.3550604306493742 * math.pi / (4 * math.atan(0.125))
    move = atv.montecarlo.InterphaseRotationMove(limit)
    frame = _rotation_frame(0.125)
    mc = atv.montecarlo.MC(1.0, 2, units="lj")
    mc.set_mover(move)
    mc.set_evaluator(atv.potentials.bond.Harmonic([0.75], [1.0]))
    mc.run(frame, 0)
    keys = ("x", "y", "z", "ix", "iy", "iz")
    before = np.column_stack([frame["atoms"][key] for key in keys])
    assert mc.run(frame, 1) == mc.attempts() == 1
    assert mc.attempts("displace") == mc.accepts() == 0
    assert move.forward_count is move.reverse_count is move.log_proposal_ratio is None
    np.testing.assert_array_equal(np.column_stack([frame["atoms"][key] for key in keys]), before)
    assert mc.current_energy() == pytest.approx(3 * (math.sqrt(65 / 64) - 1) ** 2, rel=1e-8)


@pytest.mark.parametrize("stiffness, accepted", [(0.0, True), (1e6, False)])
def test_pivot_moves_second_tag_fragment_or_restores_it(stiffness, accepted):
    import molpy
    from atomiverse.montecarlo import PivotMove

    frame = _linear_polymer_frame([[(28, 5, 5), (29, 5, 5), (0, 5, 5), (1, 5, 5)]])
    atoms = frame["atoms"]
    atoms.insert("tag", np.array([77, 42, 18, 7], dtype=np.int32))
    atoms.insert("ix", np.array([0, 0, 1, 1], dtype=np.int32))
    angle = molpy.Block()
    for key, value in zip(("atomi", "atomj", "atomk", "type_id"), (0, 1, 2, 0), strict=True):
        angle.insert(key, np.array([value], dtype=np.uint32))
    frame["angles"] = angle
    mc = MC(1.0, 191, units="lj")
    mc.set_evaluator(atv.potentials.angle.Cosine([stiffness]))
    mc.set_mover(PivotMove(paths=[(42, 18)], max_angle=np.pi))
    mc.run(frame, 0)
    keys = ("x", "y", "z", "ix", "iy", "iz")
    before = np.column_stack([frame["atoms"][key] for key in keys])
    assert mc.run(frame, 1) == mc.attempts("displace") == 1
    assert mc.accepts("displace") == accepted
    after = np.column_stack([frame["atoms"][key] for key in keys])
    np.testing.assert_array_equal(after[:2], before[:2])
    if accepted:
        assert np.all(np.any(after[2:] != before[2:], axis=1))
    else:
        np.testing.assert_array_equal(after, before)
    assert mc.current_energy() == frame.meta["energy"] == 0.0


@pytest.mark.parametrize("parallel", [False, True])
def test_local_closure_moves_the_chain(parallel):
    from atomiverse.montecarlo import ConRotMove, ParallelRotationMove

    x, y, z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    if parallel:
        s, seed, limit = -0.125, 7, 0.27677423017377223
        bonds = [x, (0, 1, s), x, (0, 1, 1), z, x]
    else:
        s, seed, limit = 0.125, 1, 0.34201705474148597
        bonds = [x, (0, 1, s), (1, 0, -s), y, z, x, y]
    points = np.cumsum([(4.0, 4.0, 4.0), *bonds], axis=0)
    frame = _linear_polymer_frame([points])
    mc = MC(1.0, seed, units="lj")
    mc.set_evaluator(atv.potentials.bond.Harmonic([0.75], [1.0]))
    # Avoid a library-dependent draw for a one-element distribution.
    path = list(range(len(points) if not parallel else 6))
    mc.set_mover((ParallelRotationMove if parallel else ConRotMove)([path, path], limit))
    assert mc.run(frame, 1) == mc.accepts("displace") == 1
    points[2 : None if parallel else 3, 2] -= 2 * s
    actual = np.column_stack([frame["atoms"][axis] for axis in "xyz"])
    np.testing.assert_allclose(actual, points, rtol=0, atol=1e-8)
    energy = 0.75 * np.sum((np.linalg.norm(bonds, axis=1) - 1) ** 2)
    assert mc.current_energy() == pytest.approx(energy, abs=1e-10)


@pytest.mark.parametrize("parallel", [False, True])
def test_complete_closure_reports_only_valid_proposals(parallel):
    from atomiverse.montecarlo import ConRotMove, ParallelRotationMove

    n = 6 if parallel else 8
    cls = ParallelRotationMove if parallel else ConRotMove
    move = cls([list(range(n))] * 2, 0.34201705474148597, all_roots=True)
    assert move.log_proposal_ratio is None
    points = [(4, 4, 4), (5, 4, 4), (5, 5, 4.125)]
    if parallel:
        points.extend([(6, 5, 4.125), (6, 6, 5.125), (6, 6, 6.125)])
    else:
        points.extend([(6, 5, 4), (6, 6, 4), (6, 6, 5), (7, 6, 5), (7, 7, 5)])
    for valid in (True, False):
        frame = _linear_polymer_frame([points if valid else [(i, 4, 4) for i in range(n)]])
        mc = MC(1.0, 1, units="lj")
        mc.set_evaluator(atv.potentials.bond.Harmonic([0.75], [1.0]))
        mc.set_mover(move)
        assert mc.run(frame, 1) == 1
        if valid:
            assert (move.forward_count, move.reverse_count) == ((2, 2) if parallel else (10, 8))
            assert np.isfinite(move.log_proposal_ratio)
        else:
            assert move.forward_count is move.reverse_count is move.log_proposal_ratio is None


def test_python_polymer_movers_compose_with_bonded_evaluator():
    from atomiverse.montecarlo import CBMCMove, TorsionMove

    frame = _linear_polymer_frame([[(4, 5, 6), (5, 5, 6), (5, 6, 6), (6, 6, 7)]])
    mc = MC(1.0, 6203)
    mc.set_evaluator(atv.potentials.bond.Harmonic([0.75], [1.0]))
    mc.set_mover(
        MoveSelector()
        .add(TorsionMove(paths=[(1, 2)], max_angle=0.8), weight=1)
        .add(
            MoveSelector().add(
                CBMCMove(paths=[(1, 2, 3)], trials=3, bond_sigma=0.7, bias_beta=1.0),
                weight=1,
            ),
            weight=2,
        )
    )
    assert mc.run(frame, 20) == 20
    assert mc.attempts() == mc.attempts("displace") == 20
    assert mc.accepts() > 0
    assert list(frame["bonds"]["atomi"]) == [0, 1, 2]
    assert np.isfinite(mc.current_energy())


@pytest.mark.parametrize("bridge", [False, True])
def test_cbmc_moves_the_path_and_reports_its_proposal(bridge):
    from atomiverse.montecarlo import CBMCMove, ExtendedCBMCMove

    # The terminal path carries its branches along, the bridge leaves them.
    backbone = [(29.8, 5, 5), (0.4, 5, 5), (1, 5, 5), (1.6, 5, 5)]
    frame = _linear_polymer_frame(
        [backbone, [(0.4, 5.6, 5), (0.4, 6.2, 5)], [(1, 4.4, 5)]],
        extra_bonds=[(1, 4), (2, 6)],
    )
    tags = [7, 42, 18, 25, 12, 77, 94]
    atoms = frame["atoms"]
    atoms.insert("tag", np.array(tags, dtype=np.int32))
    atoms.insert("type_id", np.zeros(7, dtype=np.uint32))
    for axis in ("ix", "iy", "iz"):
        atoms.insert(axis, np.arange(7, dtype=np.int32))
    before = np.column_stack([np.asarray(atoms[k]) + 30.0 * np.asarray(atoms["i" + k]) for k in "xyz"])
    driver = MC(100.0, 191, units="lj")
    driver.set_evaluator(atv.potentials.bond.Harmonic([2.0], [0.6]))
    driver.set_evaluator(LJCut(0.015, 0.24, 2.5))
    driver.set_neighbor(NeighborList(2.5, 0.4))
    if bridge:
        move = ExtendedCBMCMove([tags[:4]], 2, 0.6, 0.1)
    else:
        move = CBMCMove([tags[:3]], 2, 0.6, 0.1, move_branches=True)
    assert move.last_proposal is None
    driver.set_mover(move)
    assert driver.run(frame, 1) == driver.accepts() == 1
    for direction in ("forward", "reverse"):
        pools = np.asarray(move.last_proposal[direction]).reshape(2, 2)
        np.testing.assert_allclose(pools.sum(axis=1), 1.0, atol=1e-10, rtol=0)
    atoms = frame["atoms"]
    delta = np.column_stack([np.asarray(atoms[k]) + 30.0 * np.asarray(atoms["i" + k]) for k in "xyz"]) - before
    assert np.all(delta[[1, 2]] != 0)
    if bridge:
        np.testing.assert_array_equal(delta[[0, 3, 4, 5, 6]], 0)
    else:
        np.testing.assert_array_equal(delta[0], 0)
        np.testing.assert_allclose(delta[[3, 4, 5, 6]], delta[[2, 1, 1, 2]], atol=1e-12, rtol=0)


def test_mc_constructors_use_explicit_or_current_unit_style():
    previous_style = atv.units.units_style()
    try:
        atv.units.set_units("metal")
        assert MC(seed=1).units_style == "metal"
        assert MC(300.0, 1, units="real").units_style == "real"
        assert NptMC(300.0, 1.0, 1, units="real").units_style == "real"
        assert GCMC(300.0, -1.0, 40.0, 1, units="lj").units_style == "lj"
        assert KMC(seed=1, units="real").units_style == "real"
    finally:
        atv.units.set_units(previous_style)


def test_identity_exchange_swaps_terminal_sites():
    from atomiverse.montecarlo import AtomIdentityExchangeMove

    frame = _linear_polymer_frame([[(2, 4, 4), (4, 4, 4), (5, 4, 4)]])
    frame.meta["units_style"] = "metal"
    atoms = frame["atoms"]
    atoms.insert("tag", np.array([17, 41, 83], dtype=np.int32))
    atoms.insert("charge", np.array([1.0, 0.0, -1.0]))
    atoms.insert("type_id", np.array([0, 1, 2], dtype=np.uint32))
    for key in ("ix", "iy", "iz"):
        atoms.insert(key, np.array([-1, 0, 1], dtype=np.int32))
    frame["atoms"] = atoms
    mc = MC(300.0, 42, units="metal")
    mc.set_mover(AtomIdentityExchangeMove(pairs=[(17, 83)]))
    mc.set_evaluator(atv.potentials.bond.Harmonic([2.0], [1.0]))
    assert mc.run(frame, 1) == mc.accepts() == 1
    atoms = frame["atoms"]
    assert list(atoms["x"]) == [5, 4, 2]
    for key in ("ix", "iy", "iz"):
        assert list(atoms[key]) == [1, 0, -1]
    assert list(atoms["tag"]) == [17, 41, 83]
    assert list(atoms["type_id"]) == [0, 1, 2]
    assert list(atoms["charge"]) == [1, 0, -1]
    assert list(frame["bonds"]["atomi"]) == [0, 1]
    assert list(frame["bonds"]["atomj"]) == [1, 2]


def test_identity_exchange_rejects_invalid_tag_pairs():
    from atomiverse.montecarlo import AtomIdentityExchangeMove

    with pytest.raises(ValueError, match="distinct tags"):
        AtomIdentityExchangeMove(pairs=[(0, 0)])
    for pair, message in [((0, 3), "unknown atom tag"), ((0, 1), "terminal")]:
        frame = _linear_polymer_frame([[(2, 4, 4), (4, 4, 4), (5, 4, 4)]])
        mc = MC(1.0, 42, units="lj")
        mc.set_evaluator(atv.potentials.bond.Harmonic([2.0], [1.0]))
        mc.set_mover(AtomIdentityExchangeMove(pairs=[pair]))
        with pytest.raises(ValueError, match=message):
            mc.run(frame, 1)
        assert list(frame["atoms"]["x"]) == [2, 4, 5]


def test_generalized_reptation_writes_bonds_and_centered_angles_back():
    from atomiverse.montecarlo import GeneralizedReptationMove

    frame = _linear_polymer_frame([[(29, 5, 6), (0, 5, 6), (0, 6, 6)], [(4, 8, 6), (5, 8, 6)]])
    tags = np.array([71, 5, 11, 49, 2], dtype=np.int32)
    atoms = frame["atoms"].copy()
    atoms.insert("tag", tags)
    frame["atoms"] = atoms
    angles = molpy.Block()
    for key, value in zip(("atomi", "atomj", "atomk", "type_id"), (0, 1, 2, 0), strict=True):
        angles.insert(key, np.array([value], dtype=np.uint32))
    frame["angles"] = angles

    def edges():
        return {frozenset(pair) for pair in zip(frame["bonds"]["atomi"], frame["bonds"]["atomj"], strict=True)}

    old_edges = edges()
    driver = MC(1.0, 755)
    driver.set_evaluator(atv.potentials.bond.Harmonic([0.5], [0.0]))
    driver.set_evaluator(atv.potentials.angle.Harmonic([0.1], [np.pi / 2]))
    driver.set_mover(GeneralizedReptationMove(1.0))
    for _ in range(40):
        driver.run(frame, 1)
        if driver.accepts():
            break
    assert driver.accepts() == 1
    np.testing.assert_array_equal(frame["atoms"]["tag"], tags)
    assert len(old_edges - edges()) == len(edges() - old_edges) == 1
    a, b, c = [int(frame["angles"]["atom" + key][0]) for key in "ijk"]
    assert {frozenset((a, b)), frozenset((b, c))} <= edges()
    xyz = np.stack([frame["atoms"][key] for key in "xyz"], axis=1)

    def delta(i, j):
        v = xyz[i] - xyz[j]
        return v - 30 * np.rint(v / 30)

    u, v = delta(a, b), delta(c, b)
    theta = np.arccos(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
    expected = 0.5 * sum(np.sum(delta(*edge) ** 2) for edge in edges()) + 0.1 * (theta - np.pi / 2) ** 2
    assert driver.current_energy() == pytest.approx(expected, rel=1e-12)


def test_generalized_reptation_rejects_nonuniform_angle_annotations():
    import molpy
    from atomiverse.montecarlo import GeneralizedReptationMove

    frame = _linear_polymer_frame([[(1, 2, 3), (2, 2, 3), (3, 3, 3)], [(1, 5, 3), (2, 5, 3), (3, 6, 3)]])
    angles = molpy.Block()
    for key, values in {
        "atomi": [0, 3],
        "atomj": [1, 4],
        "atomk": [2, 5],
        "type_id": [0, 0],
        "label": [8, 9],
    }.items():
        angles.insert(key, np.array(values, dtype=np.uint32))
    frame["angles"] = angles
    driver = MC(1.0, 4)
    driver.set_evaluator(atv.potentials.bond.Harmonic([0.5], [0.0]))
    driver.set_mover(GeneralizedReptationMove(1.0))
    with pytest.raises(ValueError, match="uniform topology annotations"):
        driver.run(frame, 1)


def _interphase_frame(offsets):
    # Axial two-bridge v1, d=1.5 with signs (+,-). H=L+z, T=R+2x+z.
    path = np.array(
        [
            [0, 0, 1],
            [0, 0, 0],
            [5 / 12, 0.909059342886309, 0],
            [13 / 12, 0.60349317721024, -0.679841800678349],
            [1.5, 0, 0],
            [3.5, 0, 1],
        ]
    )
    frame = _linear_polymer_frame([path + np.array([8 + a, 8, 8]) for a in offsets])
    atoms = frame["atoms"]
    atoms.insert("group_mask", np.tile(np.array([0, 0, 1, 2, 0, 0], dtype=np.uint64), len(offsets)))
    atoms.insert("tag", np.arange(1, len(offsets) * 6 + 1, dtype=np.int32))
    frame["atoms"] = atoms
    starts = np.array([6 * i + j for i in range(len(offsets)) for j in range(4)], dtype=np.uint32)
    angles = molpy.Block()
    for i, k in enumerate("ijk"):
        angles.insert("atom" + k, starts + i)
    angles.insert("type_id", np.zeros(len(starts), dtype=np.uint32))
    frame["angles"] = angles
    return frame


def _interphase_terms(driver):
    driver.set_evaluator(atv.potentials.bond.Harmonic([0.5], [0.0]))
    driver.set_evaluator(atv.potentials.angle.Harmonic([1.0], [np.pi / 2]))


def test_interchain_bridge_read_only_parameters():
    # The cosine rounds to one at this angle. Preserve the supplied radians.
    move = atv.montecarlo.InterchainBridgeMove(0.5, min_exit_angle=1e-9)
    assert move.search_radius == 0.5
    assert move.min_exit_angle == 1e-9
    assert atv.montecarlo.InterchainBridgeMove(0.5).min_exit_angle == 0.0
    with pytest.raises(AttributeError):
        move.search_radius = 1.0
    with pytest.raises(AttributeError):
        move.min_exit_angle = 0.0


@pytest.mark.parametrize("n", [2, 3])
def test_interchain_bridge_reports_its_last_proposal(n):
    # Axial two-bridge v1, beta=1. D=d^2*y^2*abs(z). A third marked
    # path at 0.45 loses its feasible partner on exchanging the first two.
    offsets = [0, -0.3, 0.45][:n]
    for seed in range(16):
        frame = _interphase_frame(offsets)
        mc = atv.montecarlo.MC(1.0, seed, units="lj")
        _interphase_terms(mc)
        mc.set_neighbor(atv.neighbor.NeighborList(0.5, 0.1))
        move = atv.montecarlo.InterchainBridgeMove(0.5, np.pi / 2)
        mc.set_mover(move)
        mc.run(frame, 1)
        p = move.last_proposal
        if p is not None and list(p["tags"]) == [2, 8] and mc.accepts():
            break
    assert mc.accepts() == 1
    assert list(p["tags"]) == [2, 8]
    assert list(p["pairs"]) == [n - 1, 1]
    assert list(p["forward"]) == [2, 4]
    assert list(p["reverse"]) == [4, 4]
    np.testing.assert_allclose(p["old_determinants"], [1.2640808481363048] * 2, rtol=1e-10, atol=0)
    np.testing.assert_allclose(p["new_determinants"], [0.738207667259017, 1.3989307917120133], rtol=1e-10, atol=0)
    assert p["log_ratio"] == pytest.approx(-0.25663479155288466 if n == 2 else 0.43651238900706063, abs=1e-10)
    # The two marked paths exchanged their middle bond.
    edges = {frozenset(edge) for edge in zip(frame["bonds"]["atomi"], frame["bonds"]["atomj"], strict=True)}
    assert {frozenset((2, 9)), frozenset((8, 3))} <= edges
    # Unit bonds and right angles fix x, t and z. Only the exit bend costs energy.
    expected = 0.0
    for i, j in enumerate([1, 0, 2][:n]):
        d = 1.5 + offsets[j] - offsets[i]
        x = (d * d - 1) / (2 * d)
        t = (1 - x * (d - x)) / math.sqrt(1 - x * x)
        z = math.copysign(math.sqrt(2 - (d - x) ** 2 - t * t), frame["atoms"]["z"][6 * j + 3] - 8)
        expected += 4.5 + (math.acos((z - 2 * x) / math.sqrt(5)) - math.pi / 2) ** 2
    assert mc.current_energy() == pytest.approx(expected, rel=1e-8, abs=0)


def test_interchain_reverse_count_keeps_disjoint_pair():
    # Two independent copies of the axial two-bridge construction. Both
    # L pairs remain feasible after either exchange, with no cross edges.
    frame = _interphase_frame([0, -0.3, 6, 5.7])
    mc = atv.montecarlo.MC(1.0, 42, units="lj")
    _interphase_terms(mc)
    mc.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    move = atv.montecarlo.InterchainBridgeMove(0.5, np.pi / 2)
    mc.set_mover(move)
    mc.run(frame, 1)
    assert list(move.last_proposal["pairs"]) == [2, 2]


@pytest.mark.parametrize("reason", ["one-infeasible", "inverse", "cutoff"])
def test_interchain_bridge_null_attempt(reason):
    offsets = [0, -0.49 if reason == "one-infeasible" else -0.3]
    frame = _interphase_frame(offsets)
    atoms = frame["atoms"]
    if reason == "one-infeasible":
        # One cross has d=0.935<1. The other has scaled d=1.99/0.95.
        for key in "xyz":
            data = np.asarray(atoms[key]).copy()
            data[6:] = data[7] + 0.95 * (data[6:] - data[7])
            atoms.insert(key, data)
    if reason == "inverse":
        # Reflect the initial Q. Both crosses have valid roots but this
        # exit angle (1.64 rad) is outside the reverse support.
        z = atoms["z"].copy()
        z[3] = 16 - z[3]
        atoms.insert("z", z)
    frame["atoms"] = atoms
    before = {(name, key): frame[name][key].copy() for name in ("atoms", "bonds", "angles") for key in frame[name]}
    mc = atv.montecarlo.MC(1.0, 7, units="lj")
    _interphase_terms(mc)
    mc.set_neighbor(atv.neighbor.NeighborList(0.5, 0.1))
    move = atv.montecarlo.InterchainBridgeMove(0.25 if reason == "cutoff" else 0.5, 1.7 if reason == "inverse" else 0.0)
    mc.set_mover(move)
    mc.run(frame, 1)
    assert mc.accepts() == 0 and move.last_proposal is None
    for (name, key), arr in before.items():
        np.testing.assert_array_equal(frame[name][key], arr)
