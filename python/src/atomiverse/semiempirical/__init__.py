"""Semiempirical electronic structure with native CPU/CUDA method selection.

**Semiempirical** means a quantum-mechanical model of the valence electrons in
which the expensive electron-electron integrals are mostly dropped and the
survivors replaced by numbers fitted once per chemical element. The
approximation that does the dropping is NDDO — *neglect of diatomic
differential overlap* — and AM1, *Austin Model 1*, is one parameterization of
it. The result costs far less than a Gaussian-basis Hartree-Fock solve and far
more than a classical force field, and it is only as good as its fit.

For closed-shell H/C/N/O molecules, pass ``IPEA()`` to
``Hessian.set_evaluator``. The driver returns the Cartesian Hessian in eV/Å² and projected modes in cm⁻¹.

For vertical singlet sticks of an isolated neutral closed-shell H/C/N/O molecule,
use ``StdaXtb(frame, energy_cutoff_ev=18.0).solve(3)``. This reads the geometry
once and returns energies in eV and dimensionless oscillator strengths.

For energy evaluators, ``calc_energy(frame)`` writes the energy and the
atom charges and leaves force columns alone; ``single_point(frame, method)`` is
the same call. It returns the total energy [Hartree], ``converged`` and ``iterations``:
an ``EnergyResult``, which for the NDDO methods also has the terms of ``AM1Result``.
``calc_forces(frame)`` also writes the forces and returns them as an
(N, 3) array. ``last_energy()``, ``last_charges()`` and the further ``last_*()``
methods read the last evaluation back, energies in the units of its frame.
Mounted with ``set_evaluator`` on a driver, a method computes forces when the
driver needs them: ``MD.set_evaluator`` gives semiempirical Born-Oppenheimer
molecular dynamics (the electrons re-converged at every geometry the nuclei
reach). CPU AM1/RM1 forces use three-direction analytic
Cartesian derivatives of the pair integrals and core repulsion, contracted
with the converged density. The model parameters are unchanged. Electronic
stationarity is required: both density and energy tolerances must be met.
The vibrational Hessian remains a finite difference of forces. Canonical deep paths:
``atomiverse.semiempirical.AM1`` / ``AM1Result`` and corresponding RM1,
MNDO and PM3 constructors/results; the top-level names are identity exports.

Example::

    import atomiverse as atv

    am1 = atv.semiempirical.AM1(charge=0)
    am1.calc_energy(frame)                   # energy [eV] + charges [e] on frame
    am1.last_heat_of_formation()     # [eV] here, as last_energy()
    f = am1.calc_forces(frame)            # (N, 3) forces [eV/Å], also on fx/fy/fz

BOMD (Born-Oppenheimer molecular dynamics) is the same method in the MD
evaluator slot. The frame needs a per-atom ``mass`` column [amu] here, which a
single point does not::

    sim = atv.md.MD(units="metal")                       # Å, eV, ps, g/mol, K
    sim.set_integrator(atv.md.integrator.VelocityVerlet(0.00025))   # [ps] (0.25 fs)
    sim.set_observer(atv.md.InitVelocity(300.0, 42))     # [K], RNG seed
    sim.set_evaluator(atv.semiempirical.AM1())
    sim.run(frame, 100)

Drivers borrow the method and keep its Python owner alive. Results remain
on the original object.
Use ``device="cuda"`` for the supported native CUDA molecular subset.
"""

from atomiverse._binding import _cpp, backend_type, require_domain

from .gasteiger import GasteigerCharges

require_domain(__name__, "am1")


def GFN1(
    charge: int = 0,
    multiplicity: int = 1,
    electronic_temperature: float = 0,
    *,
    boundary=_cpp.DftbBoundary.cluster,
    device: str = "cpu",
):
    """GFN1-xTB for H/C/N/O molecules and crystals, also P and S on CPU.

    The default treats the atoms as an isolated molecule. For a neutral
    three-dimensional periodic cell at Gamma, pass
    ``boundary=atv.semiempirical.DftbBoundary.lattice``. Use the Frame box
    with lattice vectors as columns. Standalone calls register the image
    list. In a driver, cover 50 Bohr (26.46 Å) and half the longest
    cell diagonal with the neighbor list.
    The returned energy is per cell. Forces follow the Frame units.
    For a lattice, calc_stress(frame) returns compression-positive
    (xx, yy, zz, xy, xz, yz) in Frame pressure units (eV/Å³ for electronic).
    It includes D3(BJ) dispersion and uses tensor shear components.
    The call writes the cell energy, charges and extensive virial
    (frame.meta["stress"]). It preserves existing forces.

    Use method.set_solvation(ALPB("water")) for an aqueous solution and
    method.set_solvation(None) for vacuum. ALPB uses equal volumes of ideal gas
    and solution. The SCC potential acts on CM5 charges. last_charges() gives
    Mulliken charges in e. last_solvation_energy() gives the solvent contribution
    at the solution density in Frame units. To include electronic relaxation,
    subtract the vacuum total energy at the same geometry from the solution total.
    A driver must register a full neighbor list spanning the entire molecule.

    P and S each contribute nine orbitals (3s, 3p, 3d).

    Set multiplicity to one plus the unpaired count. Above 0.1 K CPU
    open shells use separate Fermi levels on shared orbitals and the
    thermal constant of the reference data (3.166808578545117e-6 Hartree/K).
    CUDA requires a singlet.
    On CPU, last_orbital_energies() copies all accepted spatial levels in ascending
    order, aligned with last_occupations(). last_homo_lumo_gap() uses the integer
    alpha count before smearing. Both use eV regardless of Frame units.
    A missing frontier level gives a NaN gap even with a valid spectrum.

    After calc_energy(frame) or calc_forces(frame), last_bond_orders() returns
    a copy of the symmetric, dimensionless Wiberg matrix in Frame atom order.
    Both axes index atoms. The diagonal is zero. Open shells include the spin
    density, and thermal calculations use the accepted fractional occupations.
    The shape is (0, 0) whenever last_charges() is empty.

    On CPU, SCC failure or a change to the convergence tolerance, mixing
    fraction or iteration limit restores the initial result state. Orbital
    energies, occupations and charges are empty. The gap, free energy and
    internal energy are NaN. Electron count, entropy, SCC iterations and
    residual are zero. Rejected or unchanged settings preserve the result.
    Failed calc_energy and calc_forces calls leave the Frame unchanged.

    set_electric_field((Fx, Fy, Fz)) applies a uniform field in atomic units
    (Hartree per elementary charge per Bohr). The potential vanishes at the
    input origin, so translating a charged molecule changes its energy.
    Changing the field clears the last results. Use (0, 0, 0) to switch it off.

    CPU iteration counts include any initial block charge estimates.
    Convergence always requires the full shell residual.
    calc_energy(frame) writes free energy. calc_forces(frame) also returns analytic forces.
    Drivers borrow this instance.
    CUDA needs dense matrices that fit device memory and 32-bit indexing.
    """
    if device == "cpu":
        return _cpp.GFN1(charge, multiplicity, electronic_temperature, boundary)
    if boundary != _cpp.DftbBoundary.cluster:
        raise ValueError("GFN1 lattice requires device='cpu'")
    return backend_type(device, "GFN1", "_CudaGFN1")(charge, multiplicity, electronic_temperature)


def AM1(
    charge: int = 0,
    multiplicity: int = 1,
    *,
    device: str = "cpu",
    sto6g: bool = False,
):
    """Construct AM1 with spin multiplicity 2S+1.

    Use multiplicity=2 for a doublet or 3 for a triplet. Standalone run
    and forces solve separate spin densities above multiplicity 1, with
    the density tolerance capped at 1e-13. CUDA requires neutral, isolated CHNO in
    FP64 and limits open shells to 32 orbitals. Forces use eV/Å in
    electronic units. Reusing the method retains converged densities.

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
    """Construct native MNDO; CUDA supports neutral closed-shell CHNO."""
    return backend_type(device, "MNDO", "_CudaMNDO")(charge, multiplicity)


def PM3(
    charge: int = 0,
    multiplicity: int = 1,
    *,
    device: str = "cpu",
):
    """Construct native PM3 with the same Frame/results contract as MNDO."""
    return backend_type(device, "PM3", "_CudaPM3")(charge, multiplicity)


#: Analytical linearized Poisson-Boltzmann solvent for GFN1. Use a
#: lowercase fitted name, for example ``ALPB("water")`` or ``ALPB("acetone")``.
ALPB = _cpp.ALPB

#: What ``calc_energy(frame)`` of the DFTB and xTB methods returns.
EnergyResult = _cpp.EnergyResult

#: Result of an NDDO solve, also of the charge models (``last_am1_result()``):
#: energies [eV / Hartree / kcal·mol⁻¹], Mulliken charges [e], iterations.
AM1Result = _cpp.AM1Result
RM1Result = _cpp.RM1Result
MNDOResult = _cpp.MNDOResult
PM3Result = _cpp.PM3Result


#: AM1-BCC / ABCG2 partial charges — the GAFF / GAFF2 charge model, at the frame's
#: geometry. The molecule is a molpy.Atomistic chemical graph::
#:
#:     model = atv.semiempirical.AM1BCCCharges(method=atv.semiempirical.AM1(charge=-1), correction="bcc")
#:     charges = model.assign(molecule)  # owned float64 charges [e], graph unchanged
def AM1BCCCharges(method=None, correction: str = "bcc", *, device: str | None = None):
    """Select the SCF device for fixed-geometry AM1-BCC or ABCG2.

    For ions pass AM1(charge=...) and select device="cuda" here. The
    standalone charge model takes the method's parameters and runs its own
    closed-shell solve. CUDA uses a density tolerance of at most 1e-13.
    Graph corrections always run on the host.
    """
    if method is None:
        method = AM1()
    if device is None:
        device = getattr(method, "device", "cpu")
    if device != "cpu" and getattr(method, "sto6g", False):
        raise ValueError("AM1 with STO-6G overlaps requires a local CPU calculation")
    if isinstance(method, getattr(_cpp, "_CudaAM1", ())):
        controls = method
        method = AM1(controls.charge, controls.multiplicity)
        method.set_convergence(controls.density_tol, controls.energy_tol)
        method.set_max_iter(controls.max_iter)
    return backend_type(device, "AM1BCCCharges", "_CudaAM1BCCCharges")(method, correction)


IPEA = _cpp.IPEA
#: Non-SCC closed-shell CHNO molecules and ions (mio or threeob), neutral insulating lattices (mio).
DFTB0 = _cpp.DFTB0
GFN0 = _cpp.GFN0

#: SCC-DFTB2 for H/C/N/O — Elstner et al., Phys. Rev. B 58, 7260 (1998).
#: Molecular mio also includes P and S with all nine s, p and d orbitals.
#: Use ``boundary=atv.semiempirical.DftbBoundary.cluster`` and atomic SCC.
#: See ``benchmarks/perf/semiempirical/MIO.md`` for the required citations.
#:
#: A tight-binding valence Hamiltonian built from tabulated two-centre
#: integrals with the atomic charges relaxed self-consistently. Like AM1 it
#: provides analytic forces; it also provides analytic cell stress and is
#: periodic: `boundary` chooses between an isolated molecule and a 3-D lattice
#: with an Ewald-summed charge kernel. On the mio-1-1 parameter set it
#: agrees with the reference energies to ~1e-8 eV/atom.
#:
#: Example::
#:
#:     d = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
#:     d.set_k_points(atv.semiempirical.MonkhorstPack((3, 3, 3)))
#:     forces = d.calc_forces(frame)      # (N, 3) [eV/Å]; energy on frame.meta
#:
#: Open shell (triplet O₂, one spin constant per atom)::
#:
#:     d = atv.semiempirical.DFTB2(
#:         atv.semiempirical.DftbSkSet.mio, atv.semiempirical.DftbBoundary.cluster, multiplicity=3
#:     )
#:     d.set_spin(atv.semiempirical.kDftbSpinConstantsPbeHa)
DFTB2 = _cpp.DFTB2
StdaXtb = _cpp.StdaXtb
StdaXtbResult = _cpp.StdaXtbResult
TdDftbChannel = _cpp.TdDftbChannel
TdDftbResult = _cpp.TdDftbResult

#: Closed-shell DFTB3. A nonzero molecular charge [e] or an explicit
#: electronic_temperature [K] selects the published 3ob derivative table.
#: Otherwise call set_hubbard_derivatives before a run.
#:
#: For 3ob-3-1 molecular dynamics, supply atomic numbers, masses in amu and
#: coordinates in angstroms on a metal-style Frame. The driver keeps the
#: method alive. Read its SCC diagnostics after a run::
#:
#:     se = atv.semiempirical
#:     method = se.DFTB3(se.DftbSkSet.threeob)
#:     method.set_hubbard_derivatives(se.k3obHubbardDerivsHa)
#:     md = atv.md.MD(units="metal")
#:     md.set_integrator(atv.md.integrator.VelocityVerlet(0.0001))  # ps
#:     md.set_evaluator(method)
#:     md.run(frame, 4)
#:     print(method.last_scc_residual())  # e
#:
#: Minimize, MC and vibration.Hessian also borrow a configured method via
#: set_evaluator. For path.NEB pass a list with a distinct method per image,
#: including the endpoints. Each image owns a separate charge iteration.
DFTB3 = _cpp.DFTB3
#: Published 3ob-3-1 Hubbard derivatives [Ha], indexed by atomic number.
k3obHubbardDerivsHa = _cpp.k3obHubbardDerivsHa

#: CPCM-X in water at 298.15 K for GFN2.calc_energy.
CPCMX = _cpp.CPCMX

#: GFN2-xTB for H/C/N/O/F/P/S. The default is an isolated singlet at 0 K.
#: Set electronic_temperature in kelvin for molecular singlet free energy
#: and forces with shared orbitals. last_entropy() is in units of k_B.
#: For molecules, set_solvation accepts ALPB or fitted GBSA for energies and forces,
#: CPCMX for energies with integer occupations, or None for vacuum.
#: Set multiplicity=2 for a doublet or multiplicity=3 for a triplet.
#: Isolated molecules accept spin_scale=1 for collinear spin polarization.
#: Zero (default) shares spatial orbitals and is required on a lattice.
#: For a neutral periodic singlet, use boundary=DftbBoundary.lattice and
#: calc_stress(frame) for compression-positive tensor stress at Gamma.
GFN2 = _cpp.GFN2

#: Cluster vs lattice Hamiltonian of the frame. These are
#: different Hamiltonians, not an approximation of one another: a large empty
#: box is NOT a way to get an isolated molecule once γ is Ewald-summed.
DftbBoundary = _cpp.DftbBoundary

#: Slater-Koster set (``mio`` or ``threeob``). DFTB0 defaults to mio.
#: Pass the set first to DFTB2 and DFTB3.
DftbSkSet = _cpp.DftbSkSet

#: For on-site cubic terms only, call method.set_third_order(DftbThirdOrder.diagonal).
DftbThirdOrder = _cpp.DftbThirdOrder

#: Directory of simple A-B.skf tables for a complete subset of H(s), C/N/O(s,p).
#: Both directions and self pairs need spline repulsion. The set owns the data.
#: Use DFTB2(sk_set=SlaterKosterSet(directory), boundary=DftbBoundary.cluster).
SlaterKosterSet = _cpp.SlaterKosterSet

#: D3(BJ) dispersion parameters for ``DFTB2.set_dispersion`` and ``DFTB3.set_dispersion``.
DftbD3 = _cpp.DftbD3

#: Molecular D4(BJ) dispersion parameters for ``DFTB2.set_dispersion``.
DftbD4 = _cpp.DftbD4

#: Select a fitted solvent by name for GFN2 or supply explicit cavity parameters for DFTB2.
GBSA = _cpp.GBSA

#: Shell integrals [Ha] for the molecular on-site correction.
DftbOnsiteIntegral = _cpp.DftbOnsiteIntegral

#: Regular k-point mesh for periodic DFTB calculations.
MonkhorstPack = _cpp.MonkhorstPack
#: Explicit fractional reciprocal coordinates and relative weights.
KPointList = _cpp.KPointList

#: One element's shell-resolved collinear spin constants \(W^A_{ll'}\) [Ha].
DftbSpinConstant = _cpp.DftbSpinConstant

#: Published PBE collinear spin-constant table [Ha] (Köhler).
#: Give it to ``DFTB2.set_spin`` for an open-shell solve; never applied
#: silently.
kDftbSpinConstantsPbeHa = _cpp.kDftbSpinConstantsPbeHa

#: LDA-functional collinear spin constants [Ha]. Not a default.
kDftbSpinConstantsLdaHa = _cpp.kDftbSpinConstantsLdaHa

__all__ = [
    "ALPB",
    "AM1",
    "CPCMX",
    "DFTB0",
    "DFTB2",
    "DFTB3",
    "GBSA",
    "GFN0",
    "GFN1",
    "GFN2",
    "IPEA",
    "MNDO",
    "PM3",
    "RM1",
    "AM1BCCCharges",
    "AM1Result",
    "DftbBoundary",
    "DftbD3",
    "DftbD4",
    "DftbOnsiteIntegral",
    "DftbSkSet",
    "DftbSpinConstant",
    "DftbThirdOrder",
    "EnergyResult",
    "GasteigerCharges",
    "KPointList",
    "MNDOResult",
    "MonkhorstPack",
    "PM3Result",
    "RM1Result",
    "SlaterKosterSet",
    "StdaXtb",
    "StdaXtbResult",
    "TdDftbChannel",
    "TdDftbResult",
    "k3obHubbardDerivsHa",
    "kDftbSpinConstantsLdaHa",
    "kDftbSpinConstantsPbeHa",
]

if hasattr(_cpp, "QmmmOniom"):
    QmmmOniom = _cpp.QmmmOniom
    __all__.append("QmmmOniom")
