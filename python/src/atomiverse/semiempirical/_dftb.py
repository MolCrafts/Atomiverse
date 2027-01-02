"""Density-functional tight-binding methods."""

from atomiverse._binding import _cpp, backend_type

#: Non-SCC DFTB for CHNO molecules, ions and neutral 3-D lattices.
#: At 0 K, mio and threeob lattices need a gap. Thermal lattice filling uses mio.
DFTB0 = _cpp.DFTB0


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
#: For a cluster, call ``last_cm5_charges()`` after evaluation for a copy of
#: the CM5 charges [e]. The Frame and ``last_charges()`` keep Mulliken charges.
#: Lattices and methods without a valid result return an empty CM5 array.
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
class DFTB2(_cpp.DFTB2):
    """SCC-DFTB2 with charge in e and electronic temperature in K.

    Choose the same device as Evaluate. For a molecular calculation use
    DftbBoundary.cluster and a NeighborList that covers the molecule.
    """

    def __new__(cls, sk_set, boundary=None, charge=0, multiplicity=1, electronic_temperature=0.0, *, device="cpu"):
        if device == "cpu":
            return super().__new__(cls)
        method = backend_type(device, "DFTB2", "_CudaDFTB2")
        if boundary not in (None, _cpp.DftbBoundary.cluster) or multiplicity != 1 or electronic_temperature != 0:
            raise ValueError("CUDA DFTB2 requires a closed-shell cluster at 0 K")
        return method(sk_set, charge)

    def __init__(self, sk_set, boundary=None, charge=0, multiplicity=1, electronic_temperature=0.0, *, device="cpu"):
        if boundary is None:
            super().__init__(
                sk_set, charge=charge, multiplicity=multiplicity, electronic_temperature=electronic_temperature
            )
        else:
            super().__init__(sk_set, boundary, charge, multiplicity, electronic_temperature)


TdDftbChannel = _cpp.TdDftbChannel
TdDftbResult = _cpp.TdDftbResult

#: Molecular open shells use multiplicity > 1 and set_spin. At positive
#: temperature each spin keeps its electron count. last_occupations()
#: lists the alpha levels followed by the beta levels in electrons.
#: An open shell, a nonzero molecular charge [e] or an explicit
#: electronic_temperature [K] selects the published 3ob derivative table.
#: ThreeOb also selects that table for frames containing P or S. Both
#: elements use nine orbitals (s, p and d). Explicit derivatives take priority.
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

__all__ = ["DFTB0", "DFTB2", "DFTB3", "TdDftbChannel", "TdDftbResult"]
