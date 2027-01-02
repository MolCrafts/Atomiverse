"""Extended tight-binding methods."""

from atomiverse._binding import _cpp, backend_type


def GFN1(
    charge: int = 0,
    multiplicity: int = 1,
    electronic_temperature: float = 0,
    *,
    boundary=_cpp.DftbBoundary.cluster,
    device: str = "cpu",
):
    """GFN1-xTB for molecules and crystals.

    See the [GFN1 roadmap row](https://molcrafts.github.io/Atomiverse/roadmap/semiempirical/#3-extended-tight-binding-xtb)
    for elements by backend.

    The default treats the atoms as an isolated molecule. Standalone calls
    register a full neighbor list. In a driver, set a cutoff larger than
    every unwrapped pair distance, in vacuum and in solution.

    For a neutral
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

    Use method.set_solvation(GBSA("water")) or method.set_solvation(ALPB("water"))
    for an aqueous solution. Pass None for vacuum. Set the solvent before a driver
    builds the method. method.solvation returns an independent copy of the selection,
    which set_solvation restores. Both use equal volumes of gas and solution. The SCC potential acts on CM5 charges. last_charges() gives
    Mulliken charges in e. last_solvation_energy() gives the solvent contribution
    at the solution density in Frame units. To include electronic relaxation,
    subtract the vacuum total energy at the same geometry from the solution total.

    B, F, Si, Cl, Br and I require an isolated molecule in vacuum.
    B adds three valence electrons, Si four, and each halogen seven.
    B and F contribute four orbitals (2s, 2p) per atom.
    Si, P, S and Cl each contribute nine orbitals (3s, 3p, 3d).
    Br and I use the same shell order with principal numbers 4 and 5.
    With Br or I and an N, O, P or S acceptor, a driver must register a
    full neighbor list spanning the molecule for halogen bonds.
    Lattice calculations and both solvent fits are limited to H/C/N/O/P/S.

    For ClF at 300 K, pass a Frame with atomic numbers 17 and 9 to
    ``GFN1(device="cuda", electronic_temperature=300).calc_forces(frame)``.

    Set multiplicity to one plus the unpaired count. Use 2 for a doublet
    or 3 for a triplet. Through 0.1 K the filling is integer. Above 0.1 K
    open shells use separate Fermi levels on shared orbitals and the
    thermal constant of the reference data (3.166808578545117e-6 Hartree/K).
    last_occupations() sums both spins. last_entropy() is in units of k_B.
    last_orbital_energies() copies all accepted spatial levels in ascending
    order, aligned with last_occupations(). last_homo_lumo_gap() uses the integer
    alpha count before smearing. Both use eV regardless of Frame units.
    A missing frontier level gives a NaN gap even with a valid spectrum.
    Before success, after failure and after changing SCC controls, the
    spectrum is empty and the gap is NaN.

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

    For a molecule, last_dipole() returns an independent (x, y, z) array
    in e Bohr after calc_energy(frame) or calc_forces(frame). It includes
    Mulliken charges and atomic dipoles at the converged density. Translating
    an ion by d Bohr adds charge * d to its dipole about the input origin.
    A lattice or a missing result raises RuntimeError.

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


GFN1.__module__ = __package__


def IPEA(charge: int = 0, multiplicity: int = 1, *, device: str = "cpu", with_forces: bool = True):
    """IPEA-xTB at 300 K. Charge is in e and multiplicity is 2S+1.

    Evaluate requests analytic forces. For energy alone use calc_energy(frame).
    Register a NeighborList covering the molecule on a CUDA driver.
    Standalone calls register their own list. Energies and forces follow Frame units.
    """
    if not with_forces:
        raise ValueError("Use IPEA().calc_energy(frame) for an energy without forces")
    return backend_type(device, "IPEA", "_CudaIPEA")(charge, multiplicity)


IPEA.__module__ = __package__


class GFN0(_cpp.GFN0):
    """Molecular GFN0-xTB with net charge in e and electronic temperature in K.

    Use the same device as Evaluate. Register a NeighborList covering the
    molecule and at least 40 Bohr, with a positive skin. Evaluate requests
    analytic forces and writes them, energy and EEQ charges to the Frame.
    For energy and charges alone use calc_energy(frame), which preserves forces.
    Standalone calls supply their own list.
    """

    def __new__(cls, charge=0, multiplicity=1, electronic_temperature=0, *, device="cpu", with_forces=True):
        if not with_forces:
            raise ValueError("Evaluate requests forces. Use calc_energy(frame) for energy and charges alone.")
        if device == "cpu":
            return super().__new__(cls)
        native = backend_type(device, "GFN0", "_CudaGFN0")
        if multiplicity != 1 or electronic_temperature != 0:
            raise ValueError("CUDA GFN0 requires multiplicity=1 and electronic_temperature=0 K")
        return native(charge)

    def __init__(self, charge=0, multiplicity=1, electronic_temperature=0, *, device="cpu", with_forces=True):
        super().__init__(charge, multiplicity, electronic_temperature)


GFN0.__module__ = __package__

StdaXtb = _cpp.StdaXtb
StdaXtbResult = _cpp.StdaXtbResult

#: GFN2-xTB for H/Li/B/C/N/O/F/Na/P/S/Cl/Br/I. The default is an isolated singlet at 0 K.
#: Li, B, Na, Cl, Br and I require a cluster without solvation or spin polarization.
#: Set electronic_temperature in kelvin for Helmholtz free energy and
#: forces in molecules with shared or spin-polarized orbitals and in
#: neutral singlet cells with shared spatial orbitals.
#: last_entropy() is in units of k_B.
#: last_alpha_occupations() and last_beta_occupations() give electrons
#: per orbital at fixed spin counts. last_occupations() gives their sum.
#: For molecules, set_solvation accepts ALPB or fitted GBSA for energies and forces,
#: CPCMX for energies with integer occupations, or None for vacuum.
#: Set multiplicity=2 for a doublet or multiplicity=3 for a triplet.
#: Standalone calls supply a full list. On a driver, register a NeighborList
#: covering all unwrapped molecular distances in run units, excluding skin.
#: Use positive skin at equality or give the cutoff extra margin.
#: Isolated molecules accept spin_scale=1 for collinear spin polarization.
#: Zero (default) shares spatial orbitals and is required on a lattice.
#: For a neutral periodic singlet, use boundary=DftbBoundary.lattice and
#: calc_stress(frame) for compression-positive tensor stress at Gamma.
GFN2 = _cpp.GFN2

__all__ = ["GFN0", "GFN1", "GFN2", "IPEA", "StdaXtb", "StdaXtbResult"]
