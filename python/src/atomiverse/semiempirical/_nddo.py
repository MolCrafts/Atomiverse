"""NDDO methods and their results.

AM1Result, RM1Result, MNDOResult, PM3Result and PDDGPM3Result share the same fields.
Read dipole_debye (an owned x, y, z array) and dipole_norm_debye in Debye
from calc_energy(frame) or the method's last_result() snapshot
after calc_forces(frame) or a nested evaluation. Both are None when
unavailable, including after a failed solve. The dipole of an ion depends
on the unwrapped input origin.
"""

from atomiverse._binding import _cpp, backend_type


def AM1(
    charge: int = 0,
    multiplicity: int = 1,
    *,
    device: str = "cpu",
    sto6g: bool = False,
):
    """Construct AM1 with spin multiplicity 2S+1.

    For AM1, RM1, MNDO and PM3, calc_energy(frame) returns a snapshot.
    After calc_forces(frame), use last_result() to read the snapshot.
    Closed shells report ascending orbital_energies_ev, occupations [e]
    and homo_lumo_gap_ev. Energies stay in eV. Open-shell AM1 prefixes
    each name with alpha_ or beta_. Each array access returns a copy.
    Unavailable channels have empty arrays. Gaps are NaN without both
    occupied and empty levels. After a rejected Frame or failed solve,
    last_result() reports empty orbital arrays, NaN gaps and NaN heat
    of formation. Earlier snapshots remain valid.

    For unrestricted AM1, n_alpha and n_beta count valence electrons.
    spin_populations gives alpha minus beta per atom [e] in Frame order.
    spin_squared is the expectation of total spin squared [ℏ²]. Subtract
    S(S+1) with S=(multiplicity-1)/2 to get the spin contamination.
    Unavailable diagnostics give None for scalars and an empty array.

    Positive charge removes electrons. Use multiplicity=2 for a doublet
    or 3 for a triplet. Unrestricted AM1 solves for
    both spin densities with the density tolerance capped at 1e-13.
    Pass the method to set_evaluator() on Evaluate, MD or Minimize.
    On CPU, use set_neighbor() with a cutoff covering the entire
    unwrapped molecule at every geometry.
    Each accepted step saves both densities for the next solve. Failed
    solves and rejected trials keep the previous guess for the same
    orbital layout. Forces use eV/Å in electronic units.
    CUDA ions and open shells require standalone calls on isolated CHNO
    in FP64 with at most 32 orbitals.

    For all four methods with device="cuda", standalone calls build a
    complete molecular neighbor list. When mounting a method, call
    driver.set_neighbor(atv.neighbor.NeighborList(cutoff, skin)) before
    running. Choose a cutoff in run length units larger than the greatest
    separation during the run. Every atom needs every other atom as a
    neighbor, without exclusions.

    With up to 512 orbitals and both occupied and virtual levels, CUDA
    closed-shell methods save the orbital basis with the accepted density.
    They refine that basis after motion. A cold start, uncertain gap or
    failed refinement triggers a full diagonalization on the device.
    The density and energy convergence tests apply in both cases.

    Set sto6g=True for STO-6G overlaps and legacy constants in local
    CPU calculations on H, C, N and O.
    """
    if sto6g:
        if device != "cpu":
            raise ValueError("AM1 with STO-6G overlaps requires a local CPU calculation")
        return _cpp.AM1(charge, multiplicity, sto6g)
    return backend_type(device, "AM1", "_CudaAM1")(charge, multiplicity)


def RM1(
    charge: int = 0,
    multiplicity: int = 1,
    *,
    device: str = "cpu",
):
    """Construct native RM1 with the same Frame/results contract as AM1."""
    return backend_type(device, "RM1", "_CudaRM1")(charge, multiplicity)


def MNDO(
    charge: int = 0,
    multiplicity: int = 1,
    *,
    device: str = "cpu",
):
    """Construct MNDO for a closed-shell molecule containing H, C, N or O.

    Positive charge removes electrons and negative charge adds them.
    Use a singlet (multiplicity=1) with a positive, even number of valence
    electrons and at most two per orbital. Ions use STO-6G overlaps and
    rounded integral constants. See the [NDDO roadmap](https://molcrafts.github.io/Atomiverse/roadmap/semiempirical/#1-nddo)
    for backend availability. See AM1 for the orbital result fields.
    """
    return backend_type(device, "MNDO", "_CudaMNDO")(charge, multiplicity)


def PM3(
    charge: int = 0,
    multiplicity: int = 1,
    *,
    device: str = "cpu",
):
    """Construct PM3 for a closed-shell molecule containing H, C, N or O.

    Positive charge removes electrons and negative charge adds them.
    Use a singlet (multiplicity=1) with a positive, even number of valence
    electrons and at most two per orbital. Ions use STO-6G overlaps and
    rounded integral constants. See the [NDDO roadmap](https://molcrafts.github.io/Atomiverse/roadmap/semiempirical/#1-nddo)
    for backend availability. See AM1 for the orbital result fields.
    """
    return backend_type(device, "PM3", "_CudaPM3")(charge, multiplicity)


def PDDGPM3(charge: int = 0, multiplicity: int = 1, *, device: str = "cpu"):
    """Construct PDDG/PM3 for a neutral singlet containing H, C, N and O.

    Use calc_energy(frame) for a snapshot or calc_forces(frame) for forces
    in Frame units. After either call last_result() gives energy in eV, heat
    of formation in kcal/mol and Mulliken charges in elementary charges.
    The model uses fitted atomic reference energies and adds four pair
    Gaussians to the repulsion of the refitted PM3 Hamiltonian.
    """
    return backend_type(device, "PDDGPM3", "_CudaPDDGPM3")(charge, multiplicity)


# Keep the public module path for help() and pickle.
AM1.__module__ = RM1.__module__ = MNDO.__module__ = PM3.__module__ = __package__
PDDGPM3.__module__ = __package__

#: Result of an NDDO solve, also of the charge models (``last_am1_result()``):
#: energies [eV / Hartree / kcal·mol⁻¹], Mulliken charges [e], iterations.
AM1Result = _cpp.AM1Result
RM1Result = _cpp.RM1Result
MNDOResult = _cpp.MNDOResult
PDDGPM3Result = _cpp.PDDGPM3Result
PM3Result = _cpp.PM3Result

__all__ = [
    "AM1",
    "MNDO",
    "PDDGPM3",
    "PM3",
    "RM1",
    "AM1Result",
    "MNDOResult",
    "PDDGPM3Result",
    "PM3Result",
    "RM1Result",
]
