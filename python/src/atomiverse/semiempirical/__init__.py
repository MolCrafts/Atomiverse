"""Semiempirical electronic structure with native CPU/CUDA method selection.

**Semiempirical** means a quantum-mechanical model of the valence electrons in
which the expensive electron-electron integrals are mostly dropped and the
survivors replaced by numbers fitted once per chemical element. The
approximation that does the dropping is NDDO — *neglect of diatomic
differential overlap* — and AM1, *Austin Model 1*, is one parameterization of
it. The result costs far less than a Gaussian-basis Hartree-Fock solve and far
more than a classical force field, and it is only as good as its fit.

For closed-shell H/C/N/O molecules, pass ``IPEA()`` to
``Hessian.set_evaluator``. The driver enables analytic forces internally
and returns the Cartesian Hessian in eV/Å² and projected modes in cm⁻¹.

``AM1`` publishes energy [eV], Mulliken charges [e] and nuclear forces
[eV/Å], so it serves both single points and dynamics: hand it to
``atomiverse.driver.single_point`` for one solve, call ``forces(frame)`` for
the forces, or register it with ``MD.set_evaluator`` for semiempirical
Born-Oppenheimer molecular dynamics (the electrons re-converged at every
geometry the nuclei reach). CPU AM1/RM1 forces use three-direction analytic
Cartesian derivatives of the pair integrals and core repulsion, contracted
with the converged density. The model parameters are unchanged. Electronic
stationarity is required: both density and energy tolerances must be met.
The vibrational Hessian remains a finite difference of forces. Canonical deep paths:
``atomiverse.semiempirical.AM1`` / ``AM1Result`` and corresponding RM1,
MNDO and PM3 constructors/results; the top-level names are identity exports.

Example::

    import atomiverse as atv

    am1 = atv.AM1(charge=0)
    atv.single_point(frame, am1)     # energy [eV] + charges [e] on frame
    res = am1.last_result()          # Hartree/kcal-mol detail + Mulliken
    f = am1.forces(frame)            # (N, 3) forces [eV/Å], also on fx/fy/fz

BOMD (Born-Oppenheimer molecular dynamics) is the same method in the MD
evaluator slot. The frame needs a per-atom ``mass`` column [amu] here, which a
single point does not::

    sim = atv.MD()
    sim.set_integrator(atv.VelocityVerlet(0.25))   # [fs]
    sim.set_observer(atv.InitVelocity(300.0, 42))  # [K], RNG seed
    sim.set_evaluator(atv.AM1())
    sim.run(frame, 100)

Drivers borrow the method and keep its Python owner alive. Results remain
on the original object. ``run(frame)`` updates energy/charges while preserving
Frame forces; ``forces(frame)`` also overwrites and returns analytic forces.
Use ``device="cuda"`` for the supported native CUDA molecular subset.
"""

from atomiverse._binding import _cpp, require_domain, backend_type
from .gasteiger import GasteigerCharges

require_domain(__name__, "am1")


def GFN1(
    charge: int = 0, multiplicity: int = 1, electronic_temperature: float = 0,
    *, device: str = "cpu",
):
    """GFN1-xTB for isolated closed-shell H/C/N/O molecules on CPU or CUDA.

    Set electronic_temperature in kelvin (integer pairs through 0.1 K).
    run(frame) writes free energy. forces(frame) also returns analytic forces.
    Drivers borrow this instance. Set with_forces=True for mounted gradients.
    CUDA needs dense matrices that fit device memory and 32-bit indexing.
    """
    return backend_type(device, "GFN1", "_CudaGFN1")(
        charge, multiplicity, electronic_temperature
    )


#: Concrete AM1 method — parameters assigned in the constructor
#: (``charge``, ``multiplicity``, ``max_iter``, ``density_tol``, ``energy_tol``).
def AM1(charge: int = 0, multiplicity: int = 1, max_iter: int = 200,
        density_tol: float = 1e-8, energy_tol: float = 1e-10, *, device: str = "cpu",
        sqm: bool = False):
    """Construct AM1 with spin multiplicity 2S+1.

    Use multiplicity=2 for a doublet or 3 for a triplet. Standalone run
    and forces solve separate spin densities above multiplicity 1, with
    density_tol capped at 1e-13. CUDA requires neutral, isolated CHNO in
    FP64 and limits open shells to 32 orbitals. Forces use eV/Å in
    electronic units. Reusing the method retains converged densities.

    Set sqm=True for SQM STO-6G overlaps and legacy constants in local
    CPU calculations on H, C, N and O.
    """
    if sqm:
        if device != "cpu":
            raise ValueError("AM1 SQM requires a local CPU calculation")
        return _cpp.AM1(charge, multiplicity, max_iter, density_tol, energy_tol, sqm)
    return backend_type(device, "AM1", "_CudaAM1")(
        charge, multiplicity, max_iter, density_tol, energy_tol)


def RM1(charge: int = 0, multiplicity: int = 1, max_iter: int = 200,
        density_tol: float = 1e-8, energy_tol: float = 1e-10, *, device: str = "cpu"):
    """Construct native RM1 with the same Frame/results contract as AM1."""
    return backend_type(device, "RM1", "_CudaRM1")(
        charge, multiplicity, max_iter, density_tol, energy_tol)


def MNDO(charge: int = 0, multiplicity: int = 1, max_iter: int = 200,
         density_tol: float = 1e-8, energy_tol: float = 1e-10, *, device: str = "cpu"):
    """Construct native MNDO; CUDA supports neutral closed-shell CHNO."""
    return backend_type(device, "MNDO", "_CudaMNDO")(
        charge, multiplicity, max_iter, density_tol, energy_tol)


def PM3(charge: int = 0, multiplicity: int = 1, max_iter: int = 200,
        density_tol: float = 1e-8, energy_tol: float = 1e-10, *, device: str = "cpu"):
    """Construct native PM3 with the same Frame/results contract as MNDO."""
    return backend_type(device, "PM3", "_CudaPM3")(
        charge, multiplicity, max_iter, density_tol, energy_tol)


#: Converged-solve results: energies [eV / Hartree / kcal·mol⁻¹], Mulliken
#: charges [e], iteration count, and — after a force evaluation — the flat
#: nuclear-force buffer [eV/Å].
AM1Result = _cpp.AM1Result
RM1Result = _cpp.RM1Result
MNDOResult = _cpp.MNDOResult
PM3Result = _cpp.PM3Result

#: AM1-BCC / ABCG2 partial charges — the GAFF / GAFF2 charge model, as
#: antechamber ``-c bcc`` / ``-c abcg2`` compute them, at the frame's
#: geometry. The molecule is a molpy.Atomistic chemical graph::
#:
#:     model = atv.AM1BCCCharges(method=atv.AM1(charge=-1), correction="bcc")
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
    if device != "cpu" and getattr(method, "sqm", False):
        raise ValueError("AM1 SQM requires a local CPU calculation")
    if isinstance(method, getattr(_cpp, "_CudaAM1", ())):
        method = AM1(method.charge, method.multiplicity, method.max_iter,
                     method.density_tol, method.energy_tol)
    return backend_type(device, "AM1BCCCharges", "_CudaAM1BCCCharges")(method, correction)


#: Non-SCC mio-1-1 energy, charges and forces for neutral closed-shell CHNO.
IPEA = _cpp.IPEA
DFTB0 = _cpp.DFTB0


def GFN0(charge: int = 0, *, device: str = "cpu"):
    """Return the native GFN0-xTB method for an isolated closed-shell H/C/N/O molecule.

    Supply the net charge in e and the same device ("cpu" or "cuda") as Evaluate.
    Every call publishes energy and Hamiltonian EEQ charges. Set with_forces
    to True for analytic forces. Occupations are integers.
    """
    return backend_type(device, "GFN0", "_CudaGFN0")(charge)



#: SCC-DFTB2 for H/C/N/O — Elstner et al., Phys. Rev. B 58, 7260 (1998).
#:
#: A tight-binding valence Hamiltonian built from tabulated two-centre
#: integrals with the atomic charges relaxed self-consistently. Like AM1 it
#: provides analytic forces; it also provides analytic cell stress and is
#: periodic: `boundary` chooses between an isolated molecule and a 3-D lattice
#: with an Ewald-summed charge kernel. On the mio-1-1 parameter set it
#: reproduces DFTB+ to ~1e-8 eV/atom.
#:
#: Example::
#:
#:     d = atv.DFTB2(atv.DftbSkSet.mio)
#:     d.boundary = atv.DftbBoundary.lattice
#:     d.k_mesh = (3, 3, 3)
#:     forces = d.forces(frame)      # (N, 3) [eV/Å]; energy on frame.meta
#:
#: Open shell (triplet O₂, DFTB+ ``ShellResolvedSpin = No``)::
#:
#:     d = atv.DFTB2(atv.DftbSkSet.mio, multiplicity=3)
#:     d.boundary = atv.DftbBoundary.cluster
#:     d.spin_w_ha = atv.kDftbSpinConstantsPbeHa
DFTB2 = _cpp.DFTB2
TdDftbChannel = _cpp.TdDftbChannel
TdDftbResult = _cpp.TdDftbResult

#: Neutral closed-shell DFTB3. For molecular 3ob set hubbard_du_ha explicitly.
DFTB3 = _cpp.DFTB3
#: Published 3ob-3-1 Hubbard derivatives [Ha], indexed by atomic number.
k3obHubbardDerivsHa = _cpp.k3obHubbardDerivsHa

#: Closed-shell GFN2-xTB for isolated H/C/N/O molecules. Set
#: ``method.with_forces = True`` before ``single_point(frame, method)``
#: to publish analytic forces alongside energy and Mulliken charges.
GFN2 = _cpp.GFN2

#: Cluster vs lattice Hamiltonian — DFTB+'s `C` vs `S` geometry. These are
#: different Hamiltonians, not an approximation of one another: a large empty
#: box is NOT a way to get an isolated molecule once γ is Ewald-summed.
DftbBoundary = _cpp.DftbBoundary

#: Which transcribed Slater-Koster set DFTB2 uses (``unset``, ``mio``, or
#: ``threeob``) — the required first argument of ``DFTB2(sk_set, charge=0,
#: multiplicity=1)``. ``unset`` is a sentinel that throws from launch.
DftbSkSet = _cpp.DftbSkSet

#: One element's shell-resolved collinear spin constants \(W^A_{ll'}\) [Ha].
DftbSpinConstant = _cpp.DftbSpinConstant

#: Published PBE collinear spin-constant table [Ha] (Köhler / DFTB+ appendix).
#: Assign onto ``DFTB2.spin_w_ha`` for an open-shell solve; never applied
#: silently.
kDftbSpinConstantsPbeHa = _cpp.kDftbSpinConstantsPbeHa

#: LDA-functional collinear spin constants [Ha]. Not a default.
kDftbSpinConstantsLdaHa = _cpp.kDftbSpinConstantsLdaHa

__all__ = [
    "AM1",
    "RM1",
    "MNDO",
    "PM3",
    "AM1BCCCharges",
    "GasteigerCharges",
    "AM1Result",
    "RM1Result",
    "MNDOResult",
    "PM3Result",
    "IPEA",
    "DFTB0",
    "GFN0",
    "DFTB2",
    "TdDftbChannel",
    "TdDftbResult",
    "DFTB3",
    "k3obHubbardDerivsHa",
    "GFN1",
    "GFN2",
    "DftbBoundary",
    "DftbSkSet",
    "DftbSpinConstant",
    "kDftbSpinConstantsPbeHa",
    "kDftbSpinConstantsLdaHa",
]

if hasattr(_cpp, "QmmmOniom"):
    QmmmOniom = _cpp.QmmmOniom
    __all__.append("QmmmOniom")
