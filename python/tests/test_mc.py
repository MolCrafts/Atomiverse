"""Monte Carlo Python surface tests.

Binds the claimed atomic-fluid MC domain — canonical NVT (``MC``),
isothermal-isobaric (``NptMC``) and grand-canonical μVT (``GCMC``) — through
``atomiverse.montecarlo``, with the same categorical-setter handle shape as
MD (``set_evaluator`` / ``set_neighbor`` / ``set_mover`` / ``run``).

This file asserts what a *binding* can break: the parameters are checked,
the statistics are per-verb and cumulative across ``run()`` calls, the results
are written back into the molpy Frame (positions, box, and — for μVT — a
rebuilt ``atoms`` block at the new N), and the build gates fail loud. The laws
of the ensembles are rows of ``regressions/test_ensemble.py``.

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
_NPT_TRIALS: int = 500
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
_GCMC_EQUILIBRATE: int = 3000
_GCMC_BLOCKS: int = 50
_GCMC_TRIALS_PER_BLOCK: int = 100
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


class TestMcConstruction:
    """The ensemble and mover parameters reject nonsense before any sampling."""

    def test_move_selector_chains_and_returns_self(self) -> None:
        """``add`` returns the selector so mixed ensembles read as one
        expression (the C++ ref-qualified chaining contract)."""
        selector = MoveSelector()
        assert selector.add(TranslateMove(_NVT_DELTA_A), 0.5) is selector

    def test_zero_temperature_raises(self) -> None:
        """β = 1/k_BT is undefined at T = 0 — every preset refuses it."""
        with pytest.raises(ValueError, match="temperature must be"):
            MC(0.0, _NVT_SEED)

    def test_negative_temperature_raises(self) -> None:
        with pytest.raises(ValueError, match="temperature must be"):
            MC(-10.0, _NVT_SEED)

    def test_npt_zero_temperature_raises(self) -> None:
        with pytest.raises(ValueError, match="temperature must be"):
            NptMC(0.0, 1.0e-5, _NPT_SEED)

    def test_gcmc_zero_temperature_raises(self) -> None:
        with pytest.raises(ValueError, match="temperature must be"):
            GCMC(0.0, _GCMC_MU_EV, _MASS_AMU, _GCMC_SEED)

    def test_gcmc_zero_mass_raises(self) -> None:
        """Λ = h/√(2πmk_BT) diverges at m = 0."""
        with pytest.raises(ValueError, match="mass must be"):
            GCMC(_T_MC_K, _GCMC_MU_EV, 0.0, _GCMC_SEED)

    def test_zero_displacement_raises(self) -> None:
        """A zero-width proposal never moves anything."""
        with pytest.raises(ValueError, match="delta must be"):
            TranslateMove(0.0)

    def test_negative_displacement_raises(self) -> None:
        with pytest.raises(ValueError, match="delta must be"):
            TranslateMove(-0.3)

    def test_zero_volume_half_width_raises(self) -> None:
        with pytest.raises(ValueError, match="dv_max must be"):
            VolumeMove(0.0)

    def test_insert_delete_zero_mass_raises(self) -> None:
        with pytest.raises(ValueError, match="mass must be"):
            InsertDeleteMove(1, _Z_ARGON, 0.0)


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

    def test_acceptance_ratio_matches_the_tallies(self, argon_frame: molpy.Frame) -> None:
        """``acceptance_ratio()`` is exactly accepts/attempts."""
        sim = _nvt_handle()
        sim.run(argon_frame, _NVT_TRIALS)
        assert sim.acceptance_ratio() == pytest.approx(sim.accepts() / sim.attempts(), abs=1.0e-12)

    def test_displace_verb_carries_every_trial(self, argon_frame: molpy.Frame) -> None:
        """A translate-only ensemble tallies every trial under
        ``"displace"``, and the verb-less call is the aggregate."""
        sim = _nvt_handle()
        sim.run(argon_frame, _NVT_TRIALS)
        assert sim.attempts("displace") == _NVT_TRIALS
        assert sim.attempts("displace") == sim.attempts()
        assert sim.accepts("displace") == sim.accepts()

    def test_frame_meta_energy_is_the_chain_energy(self, argon_frame: molpy.Frame) -> None:
        """The molpy Frame carries the LAST ACCEPTED energy, bit-identical
        to the handle's own bookkeeping — a rejected trial's energy must
        never survive the write-back."""
        sim = _nvt_handle()
        sim.run(argon_frame, _NVT_TRIALS)
        meta_energy = float(argon_frame.meta["energy"])
        assert np.isfinite(meta_energy)
        assert meta_energy == pytest.approx(sim.current_energy(), abs=_TOL_ENERGY_EV)

    def test_positions_written_back(self, argon_frame: molpy.Frame) -> None:
        """Accepted displacements land in the SAME molpy.Frame."""
        x_before = np.asarray(argon_frame["atoms"]["x"]).copy()
        sim = _nvt_handle()
        sim.run(argon_frame, _NVT_TRIALS)
        assert sim.accepts() > 0, "frozen chain: nothing could have moved"
        x_after = np.asarray(argon_frame["atoms"]["x"])
        assert not np.allclose(x_before, x_after), "accepted trial moves must change the positions in the frame"

    def test_atom_count_is_conserved(self, argon_frame: molpy.Frame) -> None:
        """NVT is fixed-N: nothing is inserted or deleted."""
        sim = _nvt_handle()
        sim.run(argon_frame, _NVT_TRIALS)
        assert sim.n_atoms() == _NVT_N_ATOMS
        assert sim.attempts("insert") == 0
        assert sim.attempts("delete") == 0


# ── 3. Chain continuation ───────────────────────────────────────────


class TestChainContinuation:
    """Consecutive ``run()`` calls on ONE handle extend ONE Markov chain — the standard
    ``run(equilibrate); run(sample)`` pattern. A per-call reset would show
    up as halved tallies."""

    @pytest.fixture
    def n_atoms(self) -> int:
        return _NVT_N_ATOMS

    def test_zero_trials_republish_chain_after_frame_edit(self, argon_frame: molpy.Frame) -> None:
        sim = _nvt_handle()
        sim.run(argon_frame, 0)
        original = np.array(argon_frame["atoms"]["x"], copy=True)
        argon_frame["atoms"].insert("x", original + 0.25)
        np.testing.assert_array_equal(argon_frame["atoms"]["x"], original + 0.25)
        sim.run(argon_frame, 0)
        np.testing.assert_array_equal(argon_frame["atoms"]["x"], original)
        assert sim.attempts() == sim.accepts() == 0

    def test_attempts_accumulate_across_runs(self, argon_frame: molpy.Frame) -> None:
        sim = _nvt_handle()
        sim.run(argon_frame, _NVT_TRIALS // 2)
        first = sim.attempts()
        sim.run(argon_frame, _NVT_TRIALS // 2)
        assert first == _NVT_TRIALS // 2
        assert sim.attempts() == _NVT_TRIALS, "run() must continue the chain, not restart it"

    def test_accepts_accumulate_across_runs(self, argon_frame: molpy.Frame) -> None:
        sim = _nvt_handle()
        sim.run(argon_frame, _NVT_TRIALS // 2)
        first_accepts = sim.accepts()
        sim.run(argon_frame, _NVT_TRIALS // 2)
        assert sim.accepts() >= first_accepts
        assert sim.accepts() == sim.accepts("displace")


# ── 4. Isothermal-isobaric (NPT) sampling ───────────────────────────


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


class TestNptMc:
    """The volume degree of freedom is sampled and written back."""

    def test_both_verbs_are_attempted(self, npt_frame: molpy.Frame) -> None:
        """The MoveSelector fires exactly one child per trial, and both
        children are drawn — registering two movers side by side would
        instead fire BOTH every trial."""
        sim = _npt_handle()
        sim.run(npt_frame, _NPT_TRIALS)
        assert sim.attempts("displace") > 0
        assert sim.attempts("box") > 0
        assert sim.attempts("displace") + sim.attempts("box") == _NPT_TRIALS
        assert sim.attempts() == _NPT_TRIALS

    def test_box_written_back(self, npt_frame: molpy.Frame) -> None:
        """The accepted box lands in the molpy Frame, not only in the
        handle's bookkeeping."""
        volume_before = npt_frame.box.volume()
        sim = _npt_handle()
        sim.run(npt_frame, _NPT_TRIALS)
        volume_after = npt_frame.box.volume()
        assert sim.accepts("box") > 0, "no accepted volume move to write back"
        assert volume_after != pytest.approx(volume_before, rel=1.0e-12), (
            "an accepted volume move must change the molpy Frame box"
        )
        assert volume_after == pytest.approx(sim.current_volume(), rel=1.0e-10)

    def test_run_continues_accepted_box_and_counts(self, npt_frame: molpy.Frame) -> None:
        split = _npt_handle()
        whole = _npt_handle()
        reference = _cubic_lattice_frame(_NPT_N_ATOMS, _npt_box_length())
        assert whole.run(reference, 100) == 100
        assert split.run(npt_frame, 40) == 40
        assert split.attempts() == 40
        assert split.accepts("box") > 0
        assert npt_frame.box.volume() == pytest.approx(split.current_volume(), rel=1e-10)
        assert split.run(npt_frame, 60) == 60
        assert split.attempts() == 100
        for verb in ("displace", "box"):
            assert split.attempts(verb) == whole.attempts(verb)
            assert split.accepts(verb) == whole.accepts(verb)
        assert split.current_energy() == whole.current_energy()
        assert npt_frame.box.volume() == pytest.approx(reference.box.volume(), rel=1e-10)

    def test_no_grand_canonical_verbs(self, npt_frame: molpy.Frame) -> None:
        """Insert/delete belong to μVT — NPT never proposes them."""
        sim = _npt_handle()
        sim.run(npt_frame, _NPT_TRIALS)
        assert sim.attempts("insert") == 0
        assert sim.attempts("delete") == 0
        assert sim.n_atoms() == _NPT_N_ATOMS


# ── 5. Grand-canonical (μVT) sampling ───────────────────────────────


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


class TestGcmc:
    """μVT: variable N and the atoms-block rebuild on write-back."""

    def test_atoms_block_rebuilt_at_the_new_population(self, gcmc_frame: molpy.Frame) -> None:
        """Write-back contract: ``to_molpy``
        rejects a changed row count, so the binding rebuilds the molpy
        ``atoms`` block. Every column must come back at the new N.

        Checked after EVERY block rather than once at the end: whether N
        differs from the start at one arbitrary instant is a coin flip,
        whereas "at least one block ran at a different N" over the 50
        blocks is not — and the invariant itself must hold at every one of
        them.
        """
        sim = _gcmc_handle()
        seen: set[int] = set()
        for _ in range(_GCMC_BLOCKS):
            sim.run(gcmc_frame, _GCMC_TRIALS_PER_BLOCK)
            n_now = sim.n_atoms()
            seen.add(n_now)
            atoms = gcmc_frame["atoms"]
            for column in ("x", "y", "z", "mass"):
                assert len(np.asarray(atoms[column])) == n_now, (
                    f"column '{column}' was not rebuilt at the new population N = {n_now}"
                )
        assert seen != {_GCMC_N_START}, "fixture drift: this case needs a chain that changed N"

    def test_inserted_atoms_carry_the_configured_species(self, gcmc_frame: molpy.Frame) -> None:
        """``InsertDeleteMove(type, atomic_number, mass)`` stamps the
        configured identity onto every inserted row — the mass MUST be the
        one GCMC built Λ from."""
        sim = _gcmc_handle()
        sim.run(gcmc_frame, _GCMC_EQUILIBRATE)
        masses = np.asarray(gcmc_frame["atoms"]["mass"])
        assert masses.size == sim.n_atoms()
        assert masses.size > 0, "the chain emptied the cell — nothing to check"
        assert masses == pytest.approx(np.full(sim.n_atoms(), _MASS_AMU), abs=1.0e-6)

    def test_current_energy_is_finite(self, gcmc_frame: molpy.Frame) -> None:
        sim = _gcmc_handle()
        sim.run(gcmc_frame, _GCMC_EQUILIBRATE)
        assert np.isfinite(sim.current_energy())
        assert float(gcmc_frame.meta["energy"]) == pytest.approx(sim.current_energy(), abs=_TOL_ENERGY_EV)


# ── 6. Build gates ──────────────────────────────────────────────────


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

    def test_npt_no_mover_raises(self, npt_frame: molpy.Frame) -> None:
        sim = NptMC(_T_MC_K, _NPT_P_RED * _EPS_EV / _SIGMA_A**3, _NPT_SEED)
        sim.set_evaluator(_lj(_NPT_CUTOFF_A))
        sim.set_neighbor(NeighborList(_NPT_CUTOFF_A, _NPT_SKIN_A))
        with pytest.raises(RuntimeError, match=r"(?i)mover"):
            sim.run(npt_frame, 1)

    def test_gcmc_no_mover_raises(self, gcmc_frame: molpy.Frame) -> None:
        sim = GCMC(_T_MC_K, _GCMC_MU_EV, _MASS_AMU, _GCMC_SEED)
        sim.set_evaluator(_lj(_GCMC_CUTOFF_A))
        sim.set_neighbor(NeighborList(_GCMC_CUTOFF_A, _GCMC_SKIN_A))
        with pytest.raises(RuntimeError, match=r"(?i)mover"):
            sim.run(gcmc_frame, 1)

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


def _rigid_lj_reference(positions):
    # Analytic reduced 12-6 potential shifted at 2.5 and its negative gradient.
    # Only the four intermolecular pairs contribute, each counted once.
    expected = np.zeros((4, 3))
    total = 0.0
    for i in (0, 1):
        for j in (2, 3):
            d = positions[i] - positions[j]
            d -= 10 * np.rint(d / 10)
            q = np.dot(d, d)
            if q < 2.5**2:
                s = q**-3
                total += 4 * (s**2 - s - 2.5**-12 + 2.5**-6)
                force = 24 * (2 * s**2 - s) * d / q
                expected[i] += force
                expected[j] -= force
    return total, expected


def _check_rigid_lj(frame, positions, energy):
    total, expected = _rigid_lj_reference(positions)
    assert energy == pytest.approx(total, rel=1e-8, abs=1e-10)
    sample = frame.copy()
    atv.Evaluate(units="lj").set_neighbor(NeighborList(2.5, 0.3)).set_evaluator(_rigid_lj()).run(sample)
    assert sample.meta["energy"] == pytest.approx(total, rel=1e-8, abs=1e-10)
    actual = np.column_stack([sample["atoms"]["f" + axis] for axis in "xyz"])
    np.testing.assert_allclose(actual[expected == 0], 0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(actual[expected != 0], expected[expected != 0], rtol=1e-8, atol=0)


@pytest.mark.parametrize(
    "dimer, energy",
    [
        ([(9.5, 4, 4), (10.5, 4, 4)], -0.33554567796824275),
        ([(10.25, 4.25, 4), (11.25, 4.25, 4)], 102.90093090690947),
        ([(10.25, 3.25, 4), (10.25, 4.25, 4)], -0.20300201470955437),
    ],
)
def test_rigid_analytic_lj_decks(dimer, energy):
    # Unit bond, masses 1 and 3, translated by (.75,.25,0) or quarter-turned
    # about (10.25,4,4). The same Cartesian inputs pin the C++ proposal.
    frame = _rigid_frame()
    points = np.array([*dimer, (2, 4.25, 4), (2, 5.25, 4)])
    for j, key in enumerate("xyz"):
        frame["atoms"][key][:] = points[:, j] % 10
        frame["atoms"]["i" + key][:] = np.floor(points[:, j] / 10).astype(np.int32)
    _check_rigid_lj(frame, points, energy)


@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize("reject", [False, True], ids=["downhill", "uphill"])
def test_rigid_crossing_trial(rotate, reject):
    # The engine is seeded, but the C++ library chooses how to sample its
    # distributions. Replay with no interactions to observe the proposed move.
    mc = atv.montecarlo
    move = mc.RigidRotateMove(np.pi) if rotate else mc.RigidTranslateMove(1.0)
    initial = np.array([(9.5, 4, 4), (10.5, 4, 4), (2, 4.25, 4), (2, 5.25, 4)])
    start = -0.33554567796824275
    for seed in range(1, 1025):
        replay = _rigid_frame()
        assert _rigid_chain(move, seed, epsilon=0.0).run(replay, 1) == 1
        atoms = replay["atoms"]
        trial = np.column_stack([atoms[k] + 10 * atoms["i" + k] for k in "xyz"])
        moved = np.any(trial != initial, axis=1)
        assert moved.tolist() in ([True, True, False, False], [False, False, True, True])
        delta = trial[moved] - initial[moved]
        if rotate:
            np.testing.assert_allclose(atoms["mass"][moved] @ delta, 0, rtol=0, atol=1e-12)
            assert np.linalg.norm(np.diff(trial[moved], axis=0)) == pytest.approx(1, abs=1e-12)
        else:
            np.testing.assert_allclose(delta[0], delta[1], rtol=0, atol=1e-12)
            assert np.max(np.abs(delta)) <= 1.0
        if atoms["ix"][0] != 1:
            continue
        trial_energy, _ = _rigid_lj_reference(trial)
        # At T*=0.0001 a rise of 0.1 puts the Boltzmann factor below exp(-1000).
        if (reject and trial_energy > start + 0.1) or (not reject and trial_energy < start):
            break
    else:
        pytest.fail("No crossing trial with the required energy change")
    _check_rigid_lj(replay, trial, trial_energy)

    frame = _rigid_frame()
    chain = _rigid_chain(move, seed, temperature=0.0001 if reject else 1.0)
    chain.run(frame, 0)
    before = frame.copy()
    energy = chain.current_energy()
    assert energy == pytest.approx(start, rel=1e-8)
    assert chain.run(frame, 1) == chain.attempts("displace") == 1
    assert chain.current_energy() == frame.meta["energy"]
    if reject:
        assert chain.accepts() == 0
        assert chain.current_energy() == energy
        for name in ("atoms", "bonds"):
            for key in before[name]:
                np.testing.assert_array_equal(frame[name][key], before[name][key])
        _check_rigid_lj(frame, initial, energy)
    else:
        assert chain.accepts("displace") == 1
        for j, key in enumerate("xyz"):
            np.testing.assert_allclose(frame["atoms"][key], trial[:, j] % 10, rtol=1e-8, atol=0)
            np.testing.assert_array_equal(frame["atoms"]["i" + key], np.floor(trial[:, j] / 10))
        np.testing.assert_array_equal(frame["bonds"]["atomi"], [0, 2])
        np.testing.assert_array_equal(frame["bonds"]["atomj"], [1, 3])
        np.testing.assert_array_equal(frame["atoms"]["tag"], [7, 2, 19, 4])
        assert chain.current_energy() == pytest.approx(trial_energy, rel=1e-8)
        _check_rigid_lj(frame, trial, chain.current_energy())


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


# SymPy 1.14.0, b8e7e3a61c7e:regressions/mc/metropolis/complete_closure/pins.jsonl, local.
# Replay draws.cpp for two windows, delta = -2 atan(s), rank 7 of 10 or 5 of 8.
# Seeds 774 and 1377 draw between exp(-delta_U)*44/71 and 44/71, testing the energy term.
@pytest.mark.parametrize(
    "s,seed,limit,base,draw",
    [
        (0.125, 96, 1.0678253770727746, 0, 0.60580055374196362),
        (0.125, 17, 0.26231095886105216, 8, 0.67060824088000459),
        (-0.125, 48, 0.67037322571204139, 0, 0.048658940051913978),
        (-0.125, 76, 0.59187400361797304, 8, 0.18552087282838745),
        (-0.125, 774, 0.84035204150141718, 8, 0.57596015538186274),
        (-0.125, 1377, 0.68230603517885113, 0, 0.59852912173653627),
    ],
)
def test_interphase_angle_trial(s, seed, limit, base, draw):
    frame = _rotation_frame(s)
    angle = molpy.Block()
    for key, index in zip(("atomi", "atomj", "atomk", "type_id"), (base + 2, base + 1, base + 6, 0), strict=True):
        angle.insert(key, np.array([index], dtype=np.uint32))
    frame["angles"] = angle
    move = atv.montecarlo.InterphaseRotationMove(max_angle=limit)
    mc = atv.montecarlo.MC(1.0, seed, units="lj")
    mc.set_mover(move)
    mc.set_evaluator(atv.potentials.angle.Cosine([1.0]))
    mc.run(frame, 0)
    assert (move.loop_count, move.tie_count) == (1, 1)
    assert move.log_proposal_ratio is None
    keys = ("x", "y", "z", "ix", "iy", "iz", "group_mask", "tag")
    before = np.column_stack([frame["atoms"][key] for key in keys])
    topology = {
        (name, key): np.array(frame[name][key], copy=True)
        for name, fields in (
            ("bonds", ("atomi", "atomj", "type_id")),
            ("angles", ("atomi", "atomj", "atomk", "type_id")),
        )
        for key in fields
    }
    old = mc.current_energy()
    length = math.sqrt(1 + s * s)
    assert old == pytest.approx(1 + (2 + s) / (3 * length), rel=1e-8)
    assert mc.run(frame, 1) == mc.attempts("displace") == 1
    nf, nr, ratio = (10, 8, 71 / 44) if s > 0 else (8, 10, 44 / 71)
    assert (move.forward_count, move.reverse_count) == (nf, nr)
    assert math.exp(move.log_proposal_ratio) == pytest.approx(ratio, rel=1e-8)
    delta_u = -2 * s / (3 * length)
    accepted = draw < ratio * math.exp(-delta_u)
    assert mc.accepts("displace") == accepted
    after = np.column_stack([frame["atoms"][key] for key in keys])
    for (name, key), values in topology.items():
        np.testing.assert_array_equal(frame[name][key], values)
    np.testing.assert_array_equal(after[:, 3:], before[:, 3:])
    fixed = np.ones(16, dtype=bool)
    expected = before[:, :3].copy()
    if accepted:
        fixed[base + 2 : base + 6] = False
        expected[base + 2, 2] -= 2 * s
        assert mc.current_energy() - old == pytest.approx(delta_u, rel=1e-8)
    else:
        assert mc.current_energy() == old
    np.testing.assert_array_equal(after[fixed], before[fixed])
    np.testing.assert_allclose(after[:, :3], expected, rtol=1e-8, atol=1e-10)
    # The one- and two-bond distances fix all lengths and bends.
    start, end = before[base : base + 8, :3], after[base : base + 8, :3]
    for offset in (1, 2):
        lengths = np.linalg.norm(end[offset:] - end[:-offset], axis=1)
        reference = np.linalg.norm(start[offset:] - start[:-offset], axis=1)
        np.testing.assert_allclose(lengths, reference, rtol=1e-8, atol=1e-10)
    assert frame.meta["energy"] == mc.current_energy()

    # Differentiate U=1+cos(theta) analytically at the exact returned branch.
    a, b = np.array([0, 1, -s if accepted else s]), np.array([2, 2, 1])
    cosine = (2 + a[2]) / (3 * length)
    force = np.zeros((16, 3))
    force[base + 2] = cosine * a / length**2 - b / (3 * length)
    force[base + 6] = cosine * b / 9 - a / (3 * length)
    force[base + 1] = -force[base + 2] - force[base + 6]
    atv.Evaluate(units="lj").set_evaluator(atv.potentials.angle.Cosine([1.0])).run(frame)
    actual = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
    np.testing.assert_allclose(actual, force, rtol=1e-8, atol=1e-10)
    assert frame.meta["energy"] == pytest.approx(1 + cosine, rel=1e-8)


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


# Seeds 2 and 72 exceed 55/71 and 7/9.
@pytest.mark.parametrize(
    "parallel, s, seed, limit, accepted",
    [
        (False, -0.125, 2, 0.3550604306493742, False),
        (False, 0.125, 1, 0.34201705474148597, True),
        (True, 0.125, 72, 1.2761517621132585, False),
        (True, -0.125, 7, 0.27677423017377223, True),
        (False, None, 1, 0.2, False),
        (True, None, 1, 0.2, False),
    ],
)
def test_local_closure_transaction(parallel, s, seed, limit, accepted):
    from atomiverse.montecarlo import ConRotMove, ParallelRotationMove

    x, y, z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    if s is None:
        bonds = ([x, y] * 4)[: 6 if parallel else 7]
    elif parallel:
        bonds = [x, (0, 1, s), x, (0, 1, 1), z, x]
    else:
        bonds = [x, (0, 1, s), (1, 0, -s), y, z, x, y]
    points = np.cumsum([(4.0, 4.0, 4.0), *bonds], axis=0)
    frame = _linear_polymer_frame([points])
    mc = MC(1.0, seed, units="lj")
    mc.set_evaluator(atv.potentials.bond.Harmonic([0.75], [1.0]))
    mover = ParallelRotationMove if parallel else ConRotMove
    # Avoid a library-dependent draw for a one-element distribution.
    path = list(range(6 if parallel else 8))
    mc.set_mover(mover([path, path], limit))
    assert mc.run(frame, 1) == mc.attempts() == 1
    assert mc.attempts("displace") == int(s is not None)
    assert mc.accepts() == mc.accepts("displace") == accepted
    if accepted:
        points[2 : None if parallel else 3, 2] -= 2 * s
    actual = np.column_stack([frame["atoms"][axis] for axis in "xyz"])
    np.testing.assert_allclose(actual, points, rtol=0, atol=1e-8 if accepted else 0)
    for key, start in (("atomi", 0), ("atomj", 1)):
        np.testing.assert_array_equal(frame["bonds"][key], np.arange(len(bonds)) + start)
    energy = 0.75 * np.sum((np.linalg.norm(bonds, axis=1) - 1) ** 2)
    assert mc.current_energy() == pytest.approx(energy, abs=1e-10)
    assert frame.meta["energy"] == pytest.approx(energy, abs=1e-10)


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


def test_generalized_reptation_writes_accepted_bonds_back():
    from atomiverse.montecarlo import GeneralizedReptationMove

    frame = _linear_polymer_frame([[(4, 5, 6), (5, 5, 6), (6, 5, 6)], [(4, 8, 6), (5, 8, 6), (6, 8, 6)]])
    mc = MC(1.0, 755)
    # With U(b)=0.5|b|^2 and sigma=1 at k_B T=1 LJ, the proposal
    # density cancels the Boltzmann ratio for every admissible transfer.
    mc.set_evaluator(atv.potentials.bond.Harmonic([0.5], [0.0]))
    mc.set_mover(GeneralizedReptationMove(1.0))

    def edges():
        bonds = frame["bonds"]
        return set(zip(bonds["atomi"].tolist(), bonds["atomj"].tolist(), strict=True))

    old_edges = edges()
    for _ in range(20):
        mc.run(frame, 1)
        if mc.accepts():
            break
    assert mc.accepts() == 1
    new_edges = edges()
    assert len(new_edges) == len(old_edges)
    assert len(old_edges - new_edges) == len(new_edges - old_edges) == 1
    points = np.stack([frame["atoms"][key] for key in ("x", "y", "z")], axis=1)
    delta = np.array([points[b] - points[a] for a, b in new_edges])
    delta -= 30.0 * np.rint(delta / 30.0)
    assert mc.current_energy() == pytest.approx(0.5 * np.sum(delta**2))


@pytest.mark.parametrize("fixed_endpoint", [False, True])
def test_single_candidate_cbmc_reference_density_cancels_matched_bond_energy(fixed_endpoint):
    from atomiverse.montecarlo import CBMCMove, ExtendedCBMCMove

    frame = _linear_polymer_frame([[(4, 5, 6), (5, 5, 6), (6, 5, 6)]])
    driver = MC(1.0, 164)
    driver.set_evaluator(atv.potentials.bond.Harmonic([0.5], [0.0]))
    mover = ExtendedCBMCMove if fixed_endpoint else CBMCMove
    driver.set_mover(mover(paths=[(0, 1, 2)], trials=1, bond_sigma=1.0, bias_beta=1.0))
    assert driver.run(frame, 15) == 15
    assert driver.accepts() == 15
    assert frame["atoms"]["x"][0] == 4.0
    if fixed_endpoint:
        assert frame["atoms"]["x"][2] == 6.0


@pytest.mark.parametrize("bridge", [False, True])
@pytest.mark.parametrize("accept", [False, True])
@pytest.mark.parametrize("move_branches", [False, True])
def test_cbmc_path_and_branch_displacements(bridge, accept, move_branches):
    from atomiverse.montecarlo import CBMCMove, ExtendedCBMCMove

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
    before = {key: np.array(atoms[key]).copy() for key in ("x", "y", "z", "ix", "iy", "iz")}
    driver = MC(100.0 if accept else 0.001, 191, units="lj")
    driver.set_evaluator(atv.potentials.bond.Harmonic([2.0], [0.6]))
    driver.set_evaluator(LJCut(0.015, 0.24, 2.5))
    driver.set_neighbor(NeighborList(2.5, 0.4))
    mover = ExtendedCBMCMove if bridge else CBMCMove
    options = {"move_branches": True} if move_branches else {}
    move = mover([tags[: 4 if bridge else 3]], 2, 0.6, 0.1, **options)
    assert move.last_proposal is None
    driver.set_mover(move)
    driver.run(frame, 0)
    initial = driver.current_energy()
    assert driver.run(frame, 1) == driver.attempts() == 1
    assert driver.accepts() == int(accept)
    stats = move.last_proposal
    for direction in ("forward", "reverse"):
        pools = np.asarray(stats[direction]).reshape(2, 2)
        np.testing.assert_allclose(pools.sum(axis=1), 1.0, atol=1e-10, rtol=0)
    fixed = [0, 3, 4, 5, 6] if accept else list(range(7))
    if accept and move_branches:
        fixed = [0, 3] if bridge else [0]
        for key in "xyz":
            image = "i" + key
            delta = np.asarray(frame["atoms"][key]) - before[key]
            delta += 30.0 * (np.asarray(frame["atoms"][image]) - before[image])
            np.testing.assert_allclose(delta[[4, 5, 6]], delta[[1, 1, 2]], atol=1e-13, rtol=0)
            if not bridge:
                assert delta[3] == pytest.approx(delta[2], abs=1e-13)
    for key, values in before.items():
        np.testing.assert_array_equal(np.asarray(frame["atoms"][key])[fixed], values[fixed])
    if accept:
        assert driver.current_energy() > initial
        assert all(frame["atoms"]["x"][i] != before["x"][i] for i in (1, 2))
    else:
        assert driver.current_energy() == initial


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


def test_identity_exchange_swaps_terminal_sites_and_restores_rejected_trial():
    from atomiverse.md import FixEfield
    from atomiverse.montecarlo import AtomIdentityExchangeMove

    for uphill in (False, True):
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
        if uphill:
            mc.set_evaluator(FixEfield(-1.0, 0.0, 0.0))
        mc.run(frame, 0)
        initial = mc.current_energy()
        for trial in (1, 2):
            assert mc.run(frame, 1) == 1
            assert mc.accepts() == (0 if uphill else trial)
            assert mc.current_energy() == frame.meta["energy"] == initial
            swapped = not uphill and trial == 1
            atoms = frame["atoms"]
            assert list(atoms["x"]) == ([5, 4, 2] if swapped else [2, 4, 5])
            for key in ("ix", "iy", "iz"):
                assert list(atoms[key]) == ([1, 0, -1] if swapped else [-1, 0, 1])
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


@pytest.mark.parametrize("stiff", [True, False])
def test_generalized_reptation_roundtrips_centered_angles(stiff):
    import molpy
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
    stiffness = 1e9 if stiff else 0.1
    accepts = 0
    for seed in range(24):
        driver = MC(1.0, seed)
        driver.set_evaluator(atv.potentials.bond.Harmonic([0.5], [0.0]))
        driver.set_evaluator(atv.potentials.angle.Harmonic([stiffness], [np.pi / 2]))
        driver.set_mover(GeneralizedReptationMove(1.0))
        old = {(name, key): frame[name][key].copy() for name in ("atoms", "bonds", "angles") for key in frame[name]}
        driver.run(frame, 1)
        accepts += driver.accepts()
        if not driver.accepts():
            for (name, key), value in old.items():
                np.testing.assert_array_equal(frame[name][key], value)
        np.testing.assert_array_equal(frame["atoms"]["tag"], tags)
        a, b, c = [int(frame["angles"]["atom" + key][0]) for key in "ijk"]
        i, j = [frame["bonds"]["atom" + key] for key in "ij"]
        edges = {frozenset(pair) for pair in zip(i, j, strict=True)}
        assert {frozenset((a, b)), frozenset((b, c))} <= edges
        xyz = np.stack([frame["atoms"][key] for key in "xyz"], axis=1)

        def delta(i, j, xyz=xyz):
            v = xyz[i] - xyz[j]
            return v - 30 * np.rint(v / 30)

        u, v = delta(a, b), delta(c, b)
        theta = np.arccos(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
        expected = 0.5 * np.sum(delta(i, j) ** 2) + stiffness * (theta - np.pi / 2) ** 2
        assert driver.current_energy() == pytest.approx(expected, rel=1e-12)
    assert accepts == 0 if stiff else accepts > 1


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


def _check_interphase_state(frame, permutation, offsets, energy):
    # Unit bonds and right angles fix x,y,t,z. Only the exit bend exerts
    # a nonzero angular force. Differentiate (theta-pi/2)^2 analytically.
    xyz = np.column_stack([frame["atoms"][k] for k in "xyz"])
    forces = np.zeros_like(xyz)
    bonds = set()
    angles = set()
    expected = 0.0
    for i, j in enumerate(permutation):
        ids = [6 * i, 6 * i + 1, 6 * i + 2, 6 * j + 3, 6 * j + 4, 6 * j + 5]
        d = 1.5 + offsets[j] - offsets[i]
        x = (d * d - 1) / (2 * d)
        y = np.copysign(np.sqrt(1 - x * x), xyz[ids[2], 1] - 8)
        t = (1 - x * (d - x)) / y
        z = np.copysign(np.sqrt(2 - (d - x) ** 2 - t * t), xyz[ids[3], 2] - 8)
        assert z <= 2 * x
        path = np.array([[0, 0, 1], [0, 0, 0], [x, y, 0], [d - x, t, z], [d, 0, 0], [d + 2, 0, 1]])
        np.testing.assert_allclose(xyz[ids], path + np.array([8 + offsets[i], 8, 8]), rtol=1e-8, atol=0)
        for k, delta in enumerate(np.diff(path, axis=0)):
            bonds.add(frozenset(ids[k : k + 2]))
            forces[ids[k]] += delta
            forces[ids[k + 1]] -= delta
        for k in range(1, 5):
            angles.add((ids[k], frozenset([ids[k - 1], ids[k + 1]])))
        u, v = path[3] - path[4], np.array([2, 0, 1]) / np.sqrt(5.0)
        c = (z - 2 * x) / np.sqrt(5.0)
        bend = np.arccos(c) - np.pi / 2
        expected += 4.5 + bend**2
        g = 2 * bend / np.sqrt(1 - c * c)
        fq, ft = g * (v - c * u), g * (u - c * v) / np.sqrt(5.0)
        forces[ids[3]] += fq
        forces[ids[5]] += ft
        forces[ids[4]] -= fq + ft
    edges = frame["bonds"]
    assert {frozenset(edge) for edge in zip(edges["atomi"], edges["atomj"], strict=True)} == bonds
    bends = frame["angles"]
    assert {
        (b, frozenset((a, c))) for a, b, c in zip(bends["atomi"], bends["atomj"], bends["atomk"], strict=True)
    } == angles
    assert energy == pytest.approx(expected, rel=1e-8, abs=0)
    driver = atv.Evaluate(units="lj")
    _interphase_terms(driver)
    driver.run(frame)
    actual = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])
    assert frame.meta["energy"] == pytest.approx(expected, rel=1e-8, abs=0)
    np.testing.assert_allclose(actual[forces != 0], forces[forces != 0], rtol=1e-8, atol=0)
    np.testing.assert_allclose(actual[forces == 0], 0, rtol=0, atol=1e-10)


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
def test_interchain_bridge_proposal_and_harmonic_gradient(n):
    # Axial two-bridge v1, beta=1. D=d^2*y^2*abs(z). A third marked
    # path at 0.45 loses its feasible partner on exchanging the first two.
    offsets = [0, -0.3, 0.45][:n]
    accepted = rejected = 0
    for seed in range(16):
        frame = _interphase_frame(offsets)
        mc = atv.montecarlo.MC(1.0, seed, units="lj")
        _interphase_terms(mc)
        mc.set_neighbor(atv.neighbor.NeighborList(0.5, 0.1))
        move = atv.montecarlo.InterchainBridgeMove(0.5, np.pi / 2)
        mc.set_mover(move)
        mc.run(frame, 1)
        p = move.last_proposal
        if n == 3 and (p is None or list(p["tags"]) != [2, 8]):
            continue
        assert list(p["tags"]) == [2, 8]
        assert list(p["pairs"]) == [n - 1, 1]
        assert list(p["forward"]) == [2, 4]
        assert list(p["reverse"]) == [4, 4]
        np.testing.assert_allclose(p["old_determinants"], [1.2640808481363048] * 2, rtol=1e-10, atol=0)
        np.testing.assert_allclose(p["new_determinants"], [0.738207667259017, 1.3989307917120133], rtol=1e-10, atol=0)
        assert p["log_ratio"] == pytest.approx(-0.25663479155288466 if n == 2 else 0.43651238900706063, abs=1e-10)
        perm = list(range(n))
        if mc.accepts():
            accepted += 1
            perm[:2] = [1, 0]
        else:
            rejected += 1
        _check_interphase_state(frame, perm, offsets, mc.current_energy())
    assert accepted > 0
    if n == 2:
        assert rejected > 0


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
