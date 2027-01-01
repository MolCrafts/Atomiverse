"""Gaussian-basis SCF methods (mirrors ``cpu/scf/``).

SCF is short for *self-consistent field*. These are **mean-field** methods:
each electron is treated as moving in the averaged field of all the others,
and because that field is built from the very orbitals it determines, the
equations are solved by iterating — build the field, diagonalize, rebuild —
until the total energy and the residual stop changing. The orbitals are
expanded in a fixed set of Gaussian functions, the *basis set*.

The surface is the **concrete method** — ``RHF``, ``UHF``, ``ROHF``, ``GHF``,
``RKS``, ``UKS``, ``GKS``; CUDA builds additionally carry ``CudaRHF``, ``CudaRKS`` and ``CudaUHF``.
There is no ``SCF`` facade, no ``SCFConfig`` bag and no factory: every
identity parameter is a constructor argument — the identity
(``basis``, ``charge``, ``n_alpha`` / ``n_beta``,
``xc``) is read-only afterwards, and the only I/O currency is a
``molpy.Frame``.

``DHF("6-31G", nuclear_exponents={17: 4e8}, residual=1e-8)`` uses a Gaussian
chlorine nucleus and point charges for other species. Exponents are in Bohr⁻².
Point nuclei without Gaunt include the pure small-component term by default.
Gaussian nuclei or Gaunt omit it by default. Set ``with_ssss=True`` to include
it or ``False`` to omit it without correction. Analytic forces require the full
point-nucleus interaction without Gaunt.
The optional residual bounds the occupied–virtual Fock norm in Hartree.
``nuclear_attraction(frame)`` returns independent complex V and raw W arrays.

Periodic ``KRHF`` and ``KUHF`` take a full ``MonkhorstPack`` mesh through
``set_k_points``. Use ``time_reversal=False`` and an orthorhombic Frame.
``calc_forces(frame)`` gives fixed-cell forces in eV/Å for integer filling.

For isolated HF-3c energies, ``HF3c().calc_energy(frame)`` returns the
HF/MINIX, D3(BJ), geometric counterpoise and short-range basis contributions
in Hartree. Supply ``occupations=(n_alpha, n_beta)`` for unrestricted HF.

After a converged molecular ``RHF`` or ``UHF`` call to ``calc_energy(frame)`` or
``calc_forces(frame)``, ``charges, spins = method.mulliken()`` returns independent
float64 arrays in Frame order. Charges are in e and spins count alpha
minus beta electrons. An unavailable result raises ``RuntimeError``.

For neutral isolated H/C/O molecules, use a Fine-grid PBE/STO-3G RKS
reference with ``ts = atv.scf.TkatchenkoScheffler(ks, 0.94, 20.)``.
``ts.calc_energy(frame).energy_ha`` includes the post-SCF correction.
``ts.calc_forces(frame)`` returns relaxed total forces in eV/Å and
publishes them in Frame units. ``ks.energy()`` retains the bare total. Read ``ts.correction_ha``,
``ts.volume_ratios`` and ``ts.c6`` (Hartree Bohr⁶) after convergence.

By default CPU HF uses automatic exact J/K with eightfold integral caching
within ``max_memory_mb`` (4000 MB by default). OpenMP uses the runtime thread
count by default; ``set_threads(n)`` overrides it. Other controls include
``set_convergence(tol, residual=None)``, ``set_max_iter(n)``,
``set_diis(history, start=1)``, ``set_damping(fraction)``,
``set_level_shift(shift)`` and ``set_init_guess`` (``"auto"``, ``"hcore"``, ``"minao"``,
``"huckel"`` or ``"sap"``).
Read-only properties return the current values. A value out of range raises
``ValueError`` in the setter; unsupported method/control combinations raise in
the native solver. CUDA controls retain their native
constructor settings rather than claiming unsupported CPU controls.

For molecular RHF, UHF, RKS and UKS, ``method.set_init_guess("minao")``
projects occupied neutral atomic orbitals onto the all-electron target.
Real centers need atomic data (H through Cl). The orbital basis must cover
all centers, including ghosts. Spherical targets such as def2-SVP must
retain full rank. Anything else raises ``ValueError``. RHF defaults to
``"auto"``, which takes MINAO where it is supported and the core Hamiltonian
elsewhere. UHF defaults to ``"hcore"``.

For a fresh molecular calculation, ``method.set_init_guess("huckel")``
diagonalizes an extended Hückel matrix in the full AO basis (H through Ar,
s, p and d functions). ``method.set_init_guess("sap")`` uses a superposition
of atomic potentials on the molecular grid (Z up to 86). Use
``method.set_grid(150, 770)`` for an unpruned SAP grid. Both guesses require
real, all-electron centers. GHF accepts only Hcore. A compatible saved
density takes priority over the selected cold start.

``method.initial_density(frame)`` returns an owned total AO density for
RHF and an (alpha, beta) pair for UHF. With ``with_overlap=True`` it returns
``(density, S)`` or ``(alpha, beta, S)``. Inspection ignores solve history and
leaves the Frame and previous result unchanged. Projection preserves
neutral atomic occupations even for ions, without rescaling the trace.

For RHF, UHF, ROHF, GHF, RKS and UKS, call ``method.set_ecp("def2-ECP")``
before ``calc_energy(frame)`` to replace the tabulated cores. The empty string
restores the basis default. MINIX, def2-mSVP and both def2-TZVPPD variants select def2-ECP.
Spherical ``def2-mTZVP`` selects ``def2-ECP+Stuttgart-RSC``. H–Kr retain all
electrons, Rb–La and Hf–Rn use def2-ECP, Ce–Yb and Th–Lr use Stuttgart
RSC 1997 cores of 28 and 60 electrons. Lu and Fr–Ac are unavailable.
A real heavy center requires its core even with an explicit override.
``RKS("def2-mTZVP", "PBE")`` uses the orbitals alone from B97-3c.
``method.electron_count`` is zero before the first solve and reports
the last determinant's electron count, including the effect of charge.

After a converged ``calc_energy(frame)`` or ``calc_forces(frame)``, ``UHF.spin_square()`` and
``UKS.spin_square()`` return the determinant expectation ⟨S²⟩ in units of ℏ²
as a single float. Both classes provide ``spin_contamination()`` for
⟨S²⟩ − S(S + 1), where S = |Nα − Nβ|/2.
After a successful ``UHF.delta_scf()``, both diagnostics describe the excited
determinant. A failed or unconverged solve invalidates the previous
result. Calling before a valid result is available raises ``RuntimeError``.

Two letters name each method. ``R`` (restricted) means the spin-up (alpha)
and spin-down (beta) electrons share one set of spatial orbitals, i.e. a
closed shell with every occupied orbital doubly filled; ``U``
(unrestricted) gives the two spin channels their own orbitals, which is
what an open-shell system with unpaired electrons needs. ``HF``
(Hartree-Fock) treats electron exchange exactly and leaves out electron
correlation; ``KS`` (Kohn-Sham density-functional theory) replaces both by
an approximate exchange-correlation *functional* — a recipe mapping the
electron density to an energy — chosen by the ``xc`` argument.

Example::

    import atomiverse as atv

    rhf = atv.scf.RHF(basis="STO-3G", charge=0, tol=1e-9, max_iter=100)
    result = rhf.calc_energy(frame)            # frame.meta["energy"] is eV
    print(result.energy_ha, result.converged, result.iterations)

    forces = rhf.calc_forces(frame)         # (N, 3) numpy array [eV/A]

Constructors
------------

``CPCM(basis, eps=78.4, charge=0, tol=1e-9, max_iter=100)``
    Closed-shell molecular RHF with a self-consistent reaction field.
    ``set_radii_scale(1.2)`` scales the Bondi radii. It and ``eps`` must be
    finite and positive.
    The cavity supports only H, He, C, N, O, F, Ne, P, S, Cl and Br.
    For any other element, ``calc_energy(frame)`` raises ``ValueError`` even if the
    basis set covers it. The basis must also cover every atom.
    Each sphere carries Gaussian charges on 302 Lebedev points that switch off inside another
    sphere. ``calc_forces(frame)`` returns the forces of the total free energy
    in eV/Å and also writes them to the Frame. After either call,
    ``e_solvent()`` gives the electrostatic contribution and ``energy()``
    gives the total, both in Hartree. The Frame stores the total in run units.
    Check ``converged()`` before reading either energy. Both raise
    ``RuntimeError`` unless the latest run completed and converged.
    ``set_convergence(tol, residual=None)`` sets the energy threshold in
    Hartree and the orbital-gradient threshold (default square root of tol).
    For a vertical energy, call ``target.set_nonequilibrium(reference, eps_optical)``
    with a distinct converged equilibrium CPCM and ``1 <= eps_optical <= eps``.
    Read-only ``eps_optical`` is ``None`` at equilibrium.
    The target retains the slow charges and their preparation work while
    the optical response relaxes in ``target.calc_energy(frame)``. Match the
    ordered geometry, static dielectric and radii scale. Charge and basis
    may differ. Vertical calculations reject forces and scale changes.

``UHFCPCM(basis, n_alpha, n_beta, eps=78.4, charge=0, tol=1e-11, max_iter=200)``
    Molecular unrestricted Hartree-Fock energies in the same cavity as
    ``CPCM``. Both spins see the reaction field of the total density.
    The nonnegative spin counts must sum to the molecular electron count.
    Use ``calc_energy(frame)`` and read ``energy()`` and ``e_solvent()``
    in Hartree after convergence. Forces are unavailable. All C-PCM
    methods accept ``set_convergence(tol, residual=None)``, ``set_damping(fraction)``
    and ``set_diis(history, start=1)``. Changing a setting clears the result.
    All expose the constructor arguments and ``radii_scale``, ``residual_tol``,
    ``damping``, ``diis_history`` and ``diis_start`` as read-only properties.
    Omitting ``residual`` restores ``residual_tol = sqrt(tol)``.

``RKSCPCM(basis, xc, eps=78.4, charge=0, tol=1e-11, max_iter=200)``
``UKSCPCM(basis, n_alpha, n_beta, xc, eps=78.4, charge=0, tol=1e-11, max_iter=200)``
    Restricted and unrestricted Kohn-Sham energies with the same cavity,
    settings and result accessors as ``CPCM``. Use an even electron count
    for ``RKSCPCM``. For ``UKSCPCM`` the spin counts must sum to the
    molecular electron count. Both spin channels see the field of the total density.
    Select a molecular functional such as ``"PBE"``. The read-only
    ``xc`` and ``grid`` report the functional and XC grid. Use
    ``set_grid(level)`` with ``"Fine"`` (default), ``"SG0"`` or ``"SG1"``.
    For an unpruned grid, call ``set_grid(n_radial, n_angular)``. After a
    grid change, repeat ``calc_energy(frame)`` before reading ``energy()``
    and ``e_solvent()`` in Hartree.
    Neither Kohn-Sham solvent method provides forces.

``RHF(basis, charge=0, tol=1e-9, max_iter=100, x2c=False)``
    Closed-shell Hartree-Fock. Set ``x2c=True`` for the contracted spin-free
    X2C-1e core in energies, analytic forces and RHF Hessians. The read-only ``x2c``
    property reports the choice. ECP centers are incompatible
    with X2C. Property operators remain untransformed.
    For isolated exact all-electron RHF, use
    ``rhf.set_symmetry("C2v", {"A1": 8, "B1": 0})`` to fix even electron
    counts. Omit the mapping for free filling. Read ``irrep_populations``,
    ``orbital_irreps`` and ``irrep_projector(name, occupied_only=False)``
    after convergence. Use ``clear_symmetry()`` to disable the constraint.
    For energies use ``rhf.set_density_fitting("J")`` to fit
    Coulomb only, ``"JK"`` to fit Coulomb and exchange, or ``"none"`` (default)
    for exact integrals. The supported ``rhf.aux_basis`` is
    ``"def2-universal-jkfit"``. With Cartesian g shells, force calculations
    use the tighter of the configured orbital tolerance and 1e-11.

``UHF(basis, n_alpha, n_beta, charge=0, tol=1e-8, max_iter=100, x2c=False)``
    Open-shell Hartree-Fock with ``n_alpha`` spin-up and ``n_beta``
    spin-down electrons. For spin multiplicity M = 2S + 1 (S the total spin —
    1 singlet, 2 doublet, 3 triplet) and electron count
    N_e = sum(Z - N_core) - charge: n_alpha = (N_e + M - 1)/2 and
    n_beta = (N_e - M + 1)/2. ``n_alpha + n_beta`` must equal the frame's
    N_e; a mismatch raises ``ValueError`` at ``calc_energy`` / ``calc_forces``, once the
    frame fixes N_e. Use ``uhf.set_density_fitting("JK")`` for fitted
    Coulomb and spin exchange or ``"J"`` to keep exact exchange.
    Read the selection from ``density_fitting`` and ``aux_basis``.
    With ``x2c=True``, both spins share the contracted spin-free X2C-1e
    core for energies and analytic forces. Read the choice from ``uhf.x2c``.
    Use all-electron basis sets without ECP centers. Two-electron integrals
    and property operators are unchanged. UHF Hessians exclude X2C.
    ``polarizability(frame)`` runs the zero-field SCF and returns an owned
    3 by 3 array in atomic units, indexed by dipole and field axes.
    Use stable, integer-occupation all-electron UHF in vacuum with exact
    Coulomb and exchange. On success it publishes the energy and preserves forces.

``XcFunctional(callback, ingredients="rho")``
    Pass as ``xc`` to RKS or UKS. For spin densities ``a, b``, return
    ``(f, va, vb)`` with the energy per volume and its partial derivatives
    in atomic units. With ``"rho_sigma"``, also accept the gradient products
    ``aa, ab, bb`` (unscaled dot products) and append ``vaa, vab, vbb``.
    At equal spin densities and gradients, RKS requires ``va == vb`` and,
    for ``"rho_sigma"``, ``vaa == vbb``. UKS treats the spins independently.
    The provider exposes read-only ``callback`` and ``ingredients`` properties.
    Inputs are owned NumPy vectors. Return contiguous float64 vectors of
    matching length. Each method retains the provider as ``method.xc``.

``RKS(basis, xc, charge=0, tol=1e-9, max_iter=100)``
    Closed-shell Kohn-Sham DFT.

``UKS(basis, n_alpha, n_beta, xc="LSDA", charge=0, tol=1e-8, max_iter=100)``
    Open-shell Kohn-Sham DFT; ``n_alpha`` / ``n_beta`` as for ``UHF``.

``ROHF(basis, n_alpha, n_beta, charge=0, tol=1e-10, max_iter=200)``
    Restricted open-shell HF with shared spatial orbitals and split occupation.

``GHF(basis, n_electrons, tol=1e-10, max_iter=200, spin_rotation=0.2)``
    Real two-component spinor HF. ``spin_rotation`` forwards the native per-AO
    initial moment rotation [radians]. For a spin-free Hamiltonian,
    ``calc_forces(frame)`` returns analytic forces (eV/Å in electronic units)
    and ``energy()`` gives the same solve's total in Hartree. After convergence,
    ``spin_density_block("alpha", "beta")`` returns an owned AO density block.

``ComplexGHF(basis, charge=0, tol=1e-10, max_iter=80, x2c=True, residual=None)``
    Direct complex spinor energy with a contracted all-electron X2C-1e
    core or a nonrelativistic core with ``x2c=False``. The X2C integral
    accepts shells through g (l=4). Total energies with g shells have
    not been validated. Two successive energy changes and the current
    occupied–virtual Fock norm must meet
    ``tol`` and ``residual`` (default sqrt(tol)) in Hartree. Read the total
    from ``calc_energy(frame).energy_ha`` or the ``energy`` property. The Frame
    holds the energy in its own units. No nuclear forces.

``GKS(basis, charge=0, tol=1e-11, max_iter=200, *, xc="LSDA", spin_samples=None)``
    Molecular noncollinear DFT with one electron per spinor. Choose LSDA
    (Slater exchange and VWN5 correlation) or multi-collinear PBE. Other names
    raise ``ValueError`` listing both choices. For PBE, ``spin_samples`` counts
    the full Lebedev sphere (default 770).
    Omit it for LSDA. Both choices are read-only after construction. Supply
    ``set_initial_density(P)`` in alpha then beta AO order for a complex
    guess. ``calc_fixed_energy(frame)`` evaluates that guess in Hartree.
    ``calc_energy(frame)`` solves self-consistently. Both expose ``density``,
    ``vxc``, ``veff`` and ``exc_ha``. Potentials are in Hartree. There are
    no analytic nuclear forces.

``RHFHessian(rhf).run(frame, *, return_dipole_derivatives=False)`` and ``UHFHessian(uhf).run(frame)``
    Run a fresh RHF or UHF calculation and solve nuclear CPHF. The owned float64
    Cartesian matrix has shape (3N, 3N) in eV/Å² with atom-major xyz order.
    For RHF, request dipole derivatives to receive ``(H, D)`` from that solve.
    The independent float64 array ``D[3*A+j, a]`` gives the derivative
    of dipole component a with respect to atom A's coordinate j in e.
    Only the reference energy is written to the Frame, in its energy units.
    Requires convergence, occupied and virtual orbitals and an all-electron
    basis (Cartesian or real spherical) without RI. RHF supports contracted spin-free
    X2C-1e. UHF requires a nonrelativistic core and at least
    one occupied and one virtual orbital in each spin channel (alpha and beta).
    The matrix is unweighted.

``Hessian(ks).run(frame)``
    Keep an RKS or UKS reference and return its symmetric Cartesian energy
    Hessian as a (3N, 3N) float64 array in eV/Å². Only the reference energy
    is written to the frame. Pure Cartesian all-electron UKS LSDA in vacuum
    with direct Coulomb uses analytic moving-grid response. Only this case
    accepts ``Hessian(ks, grid_response=False)`` to hold the points and weights
    fixed. The read-only property ``grid_response`` reports the constructor
    setting (default ``True``). For gaps below 0.001 Hartree the analytic response requires dense
    workspace. If it exceeds 5% of ``ks.max_memory_mb``, a ``RuntimeError``
    reports the required bytes. Raise the budget with ``ks.set_max_memory_mb(mb)``.
    On the finite-difference path, both signs of each displacement inherit
    the core potential ``ks.ecp`` and the orbital shift ``ks.level_shift``
    (default zero Hartree). An unconverged SCF raises ``RuntimeError``. For UKS, both spin diagnostics describe the restored
    reference after success and raise ``RuntimeError`` after a failed call.

``TDA(mf).solve(n_states, channel=ExcitationChannel.singlet)``
    Tamm-Dancoff excitation energies (eV) on a converged RKS reference.
    Triplets have zero transition dipoles and oscillator strengths.

``TDA(rhf).solve(n_states, channel=ExcitationChannel.singlet)``
    After ``rhf.calc_energy(frame)``, request the lowest CIS roots. The returned
    ``ExcitedStatesResult`` holds energies in eV, moments in atomic units
    and dimensionless strengths. Triplet moments and strengths vanish.

``TDA(rhf).calc_forces(frame, state=0, h=1e-3, analytic=True)``
    Solve fresh molecular RHF and return total forces on an isolated singlet.
    State zero is the first excitation. The owned (N, 3) array uses Frame
    force units. No Frame fields change. With analytic=False the central
    difference step h uses Frame length units.

``AdiabaticPropagation(evaluator, initial_amplitudes).run(frames, times_fs)``
    Return an owned complex array with one row per sample, starting in the first
    Frame's gauge. Supply ordered atoms with velocities and a normalized vector.
    Use ``TDA(rhf)`` for isolated singlet excitations or a callable returning
    energies in eV, a skew velocity coupling in inverse fs and real orthonormal
    state columns in a fixed basis. Each root must have a unique absolute overlap
    above 0.8. The path is prescribed and no surface hops occur. The read-only
    properties ``evaluator`` and ``initial_amplitudes`` return the supplied evaluator
    and an independent copy of the starting vector, respectively.

``TDHF(rhf).solve(n_states, channel=ExcitationChannel.singlet)``
    Full response including de-excitations on the retained RHF reference.
    Request 1 through the number of occupied–virtual pairs. The result uses
    the same units as CIS. An unstable channel raises ``RuntimeError``.

``ExcitedStatesResult.x`` and ``ExcitedStatesResult.y``
    For spin-conserving TDA, TDHF and TDDFT, unpack ``xa, xb = roots.x``
    and ``ya, yb = roots.y``. Each read copies the dimensionless forward
    or backward blocks in (root, occupied, virtual) order. The squared
    X norm minus the squared Y norm sums to one across spins per root.
    TDA has zero Y. Both properties are None if amplitudes are absent.

``SfTDA(uhf).solve(n_states)`` / ``SfTDHF(uhf).solve(n_states)``
    After ``uhf.calc_energy(frame)``, flip from majority to minority spin
    (alpha to beta on ties). SfTDA keeps signed energies including zero.
    SfTDHF couples reverse amplitudes and keeps positive real poles of
    positive norm above 1e-8 Hartree. The retained reference must converge.
    Both return ``ExcitedStatesResult`` with energies in eV. The triplet
    tag indicates zero transition moments and strengths for either direction.
    Large spaces use block Davidson. Each entry of ``residual_norm_ha``
    is the norm of the full eigenpair residual in Hartree, below 1e-9.
    This array is empty for solvers that omit residual diagnostics.

``Stability(rhf).run()``
    Read the latest converged RHF determinant. The returned ``StabilityResult``
    gives the lowest singlet and triplet roots in Hartree, stability flags
    and an owned alpha orbital seed in ``rotated_C``.

``Stability(rohf).run()`` / ``ROHFStability(rohf).run()``
    Read the latest converged ROHF determinant with exact Coulomb and
    exchange and no continuum solvent. The minimum over real shared spatial
    rotations is unstable below -1e-5 Ha. The orbitals remain unchanged.

``Stability(uhf).run()`` / ``UHFStability(uhf).run()``
    Read the latest converged real UHF determinant with integer occupations,
    exact Coulomb and exchange, and no continuum solvent. The owned
    ``UHFStabilityResult`` reports minima in Hartree and stability flags for
    real internal, real-to-complex and UHF-to-GHF rotations. A minimum
    below -1e-5 Ha indicates instability. The orbitals remain unchanged.

``MP2(rhf)`` / ``CudaMP2(rhf)``
    Pass an RHF, UHF, ROHF, real GHF or CudaRHF reference to ``MP2``.
    For open shells, use ``UMP2(uhf)`` or ``ROMP2(rohf)`` directly.
    For real canonical GHF use ``GMP2(ghf)`` for an all-electron energy
    without fitting, freezing or spin scaling. Its OS and SS fields are
    unassigned (zero). UHF and ROHF also correlate all electrons.
    ROHF defaults to doubles with diagonal
    spin-Fock denominators. With ``set_semicanonical(True)``, it rotates
    each spin's occupied and virtual orbitals and includes singles.
    ``CudaMP2`` explicitly requires a ``CudaRHF`` reference. Each
    ``calc_energy(frame)`` performs fresh HF followed by MP2.
    ``set_spin_scaling(os_scale, ss_scale)`` weights the raw channels as
    ``e_corr = os_scale * e_corr_os + ss_scale * e_corr_ss + e_corr_singles``.
    Use (1.2, 1/3) for SCS or (1.3, 0) for SOS.
    Fitted RHF and UHF reuse their J or JK fit for MP2 energies only
    and set ``result.ri`` to true. The fit is rebuilt for each new geometry.
    The total, correlation, opposite-spin and same-spin energies in
    ``MP2Result`` and the reference energy from ``mf.energy()`` are in Hartree.
    ``frame.meta["energy"]`` holds the correlated total in the Frame's declared
    units (eV for ``electronic``, kcal/mol for ``real``). ``set_frozen(n)`` excludes the
    ``n`` lowest occupied orbitals from the correlation sum.

``MP2(mf).calc_density(frame, order=1)``
    Return an ``MP2DensityResult`` for molecular, all-electron canonical RHF
    or UHF without fitting or scaling. Its ``energy`` is an ``MP2Result`` in Hartree.
    The dimensionless AO ``rdm1`` is a spin sum or an (alpha, beta) tuple.
    Order 2 also returns ``rdm2`` in (pq|rs) order, spin-summed or (aa, ab, bb),
    using 8 n_AO^4 bytes per block. Order 1 leaves it as None. This unrelaxed
    energy density lacks the full fixed-particle-number pair contraction.

``MP2Hessian(mp2).run(frame)``
    Differentiate canonical all-electron RHF-MP2 or UHF-MP2 forces at ±0.0001 Bohr
    in a Cartesian basis. Return an unweighted (3N, 3N) matrix in eV/Å²
    and write the original geometry's total energy in Frame units.
    UHF uses fixed spin populations and seeds each displaced solve from
    both original densities. Each spin channel needs at least one virtual
    orbital for the Hessian, even when the UMP2 energy is available.
    Use unscaled molecular MP2 without fitting.

``DMET(rhf)`` and ``HubbardDMET(t, u)``
    Call ``calc_energy(frame)`` for one-shot interacting-bath embedding with
    one ``atoms.group_mask`` bit per atom (bits 0 through 30, up to 31 fragments).
    Use isolated all-electron RHF with direct Coulomb and no density fitting
    or a gapped half-filled bond graph with hopping and interaction in Hartree.
    ``DMETResult`` gives the total and electronic shares in Hartree.
    The Frame receives the total in its own units.

``SelectedCI(rhf)``
    Run fresh molecular RHF and one adaptive variational ground state.
    ``set_selection(select_cutoff, ci_coeff_cutoff)`` sets the size of the space.
    The result holds Hartree energies, sorted spin masks and amplitudes.

``UADC3(uhf)``
    Call ``solve(n_states)`` on the retained converged UHF reference for
    neutral ADC(3) at fixed spin projection. The lowest signed roots in
    ``ADC3Result.energy_ev`` have full ``residual_norm_ha`` at most 1e-9.
    All occupied orbitals participate. No transition properties are computed.

``ADC(rhf)``
    After ``rhf.calc_energy(frame)``, use ``adc2(n_states=1)`` or ``adc2x(n_states=1)``
    for neutral singlet excitations (``ADC2Result``). Request at most the
    occupied count times the virtual count. For ionizations use
    ``ip_adc2(n_states=1)``, ``cvs_ip_adc2(n_core, n_states=1)`` or
    ``cvs_ip_adc2x(n_core, n_states=1)`` for first-order doubles interactions
    in the core-ionized space. Both CVS methods keep configurations with
    a hole among the c = n_core lowest occupied orbitals. For o occupied
    and v virtual orbitals, select 1 to o cores and up to c + v*c*(2*o-c)
    roots including satellites
    (``IPADC2Result``). Both result types expose ascending ``energy_ev`` and
    all-electron ``e_corr_mp2_ha``. ADC retains the reference and leaves the
    Frame energy unchanged.
    Use ``ip_adc2_density(n_states=1)`` for the paired ``spectrum``, full
    ``residual_norm_ha``, reference ``mo_coeff`` and unrelaxed spin-summed
    N-1 state densities ``density_mo[root, p, q]`` on converged integer RHF.
    Use ``ea_adc2(n_states=1)`` for signed attachment energies and paired
    spin-summed pole strengths in ``EAADC2Result.spec_factor``.
    For third order, ``ea_adc3(n_states=1)`` returns ``EAADC3Result`` with
    ascending ``energy_ev`` (negative for bound attachment), spin-summed
    ``spec_factor`` and ``residual_norm_ha`` at most 1e-9. Use molecular RHF
    with integer occupations, a positive gap and direct Coulomb without
    fitting. If any MP2 doubles denominator has magnitude below 1e-12 Ha,
    ``ea_adc3`` raises ``RuntimeError``. All o occupied and v virtual orbitals
    contribute to the v + o*v*v roots and full transition moments.

``UADC(uhf).cvs_ip_adc2(n_core, n_states=1)``
    ``UADC`` and ``UADC3`` name the same solver. Both accept ``mf=`` or ``uhf=``.
    Use the latest converged canonical UHF with direct Coulomb and no fitting.
    Select the lowest ``n_core`` occupied orbitals per spin or pass ``None`` for
    all occupied orbitals, including unpaired ones. The ``IPADC2Result`` gives
    ascending ``energy_ev`` across both spins, including satellites, and
    all-electron ``e_corr_mp2_ha``. The Frame retains its UHF energy.

``UADC(uhf).ip_adc3(n_states=1)``
    Compute signed ionization energies after ``uhf.calc_energy(frame)`` with
    all-electron direct UHF and integer Aufbau occupations. The result
    ``UIPADC3Result`` owns ascending ``energy_ev``, ``removed_spin`` (alpha
    or beta) and ``residual_norm_ha``. Repeat the UHF calculation after
    changing settings. The ionization calculation leaves the Frame unchanged.

``CCSD(rhf).eom_ee_ccsd(frame, n_states=1)``
    Run all-electron molecular RHF with exact integrals and solve CCSD.
    The lowest real singlet excitations are in ``EOMEECCSDResult.energy_ev``.
    Normalized right residuals and ground-state energies are in Hartree.
    Success writes the neutral CCSD total in Frame units. An invalid count,
    unsupported reference or failure to converge raises an exception.

``CC2(rhf)``
    Each ``calc_energy(frame)`` repeats closed-shell RHF and returns a ``CC2Result``
    with ``e_corr`` and ``e_tot`` in Hartree, ``iterations`` and ``converged``.
    The Frame receives the total in its own units. No gradients are computed.
    ``set_convergence(tol)``, ``set_max_iter(max_iter)`` and ``set_diis(history)``
    tune the amplitude iteration, and ``set_diis(0)`` leaves plain Jacobi updates.
    Failure to converge raises ``ValueError``.

``MP3(rhf)``
    Canonical CPU MP3 on an ``RHF`` reference. Each ``calc_energy(frame)`` performs
    fresh RHF followed by MP3. It returns an ``MP3Result`` with total energy,
    total correlation energy and its second- and third-order contributions
    in Hartree. The correlated total is written to ``frame.meta["energy"]``
    in eV. ``set_frozen(n)`` excludes the lowest occupied orbitals as in ``MP2``.

``MP4(rhf)``
    Run fresh closed-shell RHF and canonical MP4(SDTQ) with ``calc_energy(frame)``.
    Use full integrals. ``set_frozen(n)`` excludes the lowest n occupied spatial
    orbitals after RHF (default 0). The read-only ``MP4Result`` reports total,
    correlation, order increments and S, D, T, Q channels in Hartree. Q includes
    normalization. The Frame receives the correlated total in its own units.
    ``rhf.energy()`` retains the reference energy. No gradients are computed.

``CASSCF(rhf, ncas, nelecas[, weights])``
    Optimize common spatial orbitals and active-space CI coefficients.
    The method keeps the RHF or ROHF reference alive and solves it afresh on each
    call. The read-only result reports ``e_casscf`` and ``e_corr`` in Hartree.
    The Frame receives the optimized total in its own units. Only RHF supports weights and forces.
    ``set_convergence(tol)`` bounds the orbital gradient in Hartree and
    ``set_max_iter(max_iter)`` the macro-iterations.

``DirectRPA(rhf)``
    Retains a closed-shell RHF reference. After a converged ``rhf.calc_energy(frame)``,
    ``DirectRPA(rhf).run()`` returns a ``DirectRPAResult`` without changing
    the Frame. Correlation energy ``e_corr``, total energy ``e_tot``, trace
    ``tr_A`` and all ascending singlet poles ``omega_ha`` are in Hartree.
    A failed solve invalidates the reference until the next successful run.

``G0W0(rhf, linearized=False)``
    After ``rhf.calc_energy(frame)``, call ``G0W0(rhf).run()`` for the complete
    direct-RPA screened spectrum. Check ``G0W0Result.converged`` before
    reading ``mf_energy_ha`` and ``qp_energy_ha`` in reference orbital order.
    The gap, IP (minus HOMO) and EA (plus LUMO) are in eV.
    By default each level is the strongest nonlinear root and ``z_factors``
    is None. With ``linearized=True``, the result includes dimensionless
    ``z_factors`` at the RHF energies (broadening 1e-8 Hartree). A Z denominator
    within double-precision machine epsilon of zero or a nonfinite linearization
    raises RuntimeError.

    For selected levels, use ``gw = G0W0(rhf)`` and ``gw.solve_cd(orbitals)``.
    The read-only properties ``gw.nw`` and ``gw.eta_ha`` default to 100 nodes and
    0.001 Hartree. Change both with ``gw.set_contour(nw=64, eta_ha=0.002)``.
    Contour deformation returns energies in Hartree in the supplied zero-based
    orbital order. It requires converged unfitted molecular RHF and nonlinear roots.
    Screening uses all orbitals and spherical def2-universal-jkfit. A failed
    RHF call invalidates both routes until the next successful solve.

``BSE(rhf).solve(n_states=1, tda=False)``
    After ``rhf.calc_energy(frame)``, solve for the lowest closed-shell
    singlets with spectral G0W0 and exact static screening. Use ``tda=True``
    to omit de-excitations. ``BSEResult`` gives ``energy_ev``, dimensionless
    ``oscillator_strength``, and ``transition_dipole_au`` in e Bohr with
    shape (n_states, 3). The overall sign of each moment is arbitrary.
    Read the quasiparticle spectrum from ``result.gw.qp_energy_ha``.
    Use integer Aufbau occupations and repeat RHF after changing its settings.

``UBSE(uhf).solve(n_states, tda=False)``
    Call ``uhf.calc_energy(frame)`` with direct Coulomb, no density fitting
    and integer Aufbau occupations. Repeat this after changing UHF stage
    settings. Alpha and beta excitations conserve spin and share static
    screening. Set ``tda=True`` to omit de-excitations. The returned
    ``UBSEResult`` owns ``energy_ev`` (ascending neutral excitation energies)
    and ``qp_energy_ha`` (alpha and beta rows in reference orbital order).
    Dense spectral G0W0 uses def2-universal-jkfit and eta = 0.005 Hartree.

``GF2(rhf)``
    After a converged ``rhf.calc_energy(frame)``, call ``GF2(rhf).solve()`` for
    a one-shot ``GF2Result`` without changing the Frame. All Dyson poles,
    MO energies, ``e_corr`` and ``e_tot`` are in Hartree. IP (minus HOMO),
    addition energy (plus LUMO) and gap are in eV. The signed
    ``electron_count_error`` is the target minus the removal weight in electrons.
    A failed Dyson eigensolve raises ``RuntimeError``. The spectrum remains
    available when the absolute count error reaches or exceeds 1e-6 electrons,
    in which case ``converged`` is false.

``NEVPT2(rhf).calc_energy(frame, ncas, nelecas)``
    Strongly contracted NEVPT2 on closed-shell CASSCF. Supply spatial
    orbitals and an even electron count. The orbital gradient tolerance
    is ``max(rhf.tol, 1e-10)`` Hartree. Returned energies are in Hartree,
    with e_corr relative to e_casscf. Frame retains the RHF energy.

``QDNEVPT2(rhf, ncas, nelecas, weights).calc_energy(frame)``
    Hermitian strongly contracted QD-NEVPT2 with common closed-shell
    CASSCF orbitals. Nonnegative weights summing to one optimize the
    orbitals. Read-only ``ncas``, ``nelecas`` and ``weights`` preserve the input,
    including zeros for roots omitted from the model. Read selected
    ``root_energies``, ``effective_hamiltonian`` and sorted ``energies``
    in Hartree. The Frame retains the RHF total.

``FCI(rhf)`` / ``CudaFCI(rhf)``
    ``FCI`` uses the backend of its ``RHF`` or ``CudaRHF`` reference.
    ``CudaFCI`` requires ``CudaRHF``. Both keep the reference alive.
    Run fresh closed-shell RHF and full configuration interaction with
    all electrons and orbitals (up to 14 spatial orbitals and 2,000
    determinants). The returned ``FCIResult`` has read-only attributes
    ``e_fci`` and ``e_corr`` in Hartree. The latter is the difference
    from ``rhf.energy()`` in Hartree. The Frame retains the RHF energy
    in its own units.

``FCI(rhf).calc_energy(frame, n_states=1)`` and
``CASCI(rhf).calc_energy(frame, ncas, nelecas, n_states=1)``
    With an RHF reference, request the lowest fixed-orbital states in
    the zero spin-projection sector. Read total energies [Ha] from
    ``root_energies`` and corresponding 2S+1 values from ``multiplicities``.
    Root zero supplies the scalar energies. CASCI freezes the lower
    doubly occupied core and places an even number of electrons in the
    next ncas orbitals. Each call leaves the RHF energy on the Frame.
    Choose one through the determinant count, subject to the same dense
    limits as full CI. With ``rhf.set_density_fitting("J")`` or
    ``rhf.set_density_fitting("JK")``, CASCI uses the same auxiliary
    factors for both Coulomb and exchange, including in the frozen core.
    Mode ``"J"`` retains exact exchange during RHF. Use ``"none"`` for exact CASCI.

``CudaRHF(basis, charge=0, tol=1e-9, max_iter=100)`` and
``CudaUHF(basis, n_alpha, n_beta, charge=0, tol=1e-8, max_iter=100)``
raise for unsupported bases, elements or forces without a CPU fallback.
``calc_energy`` computes energy only, ``calc_forces`` computes analytic forces, and both complete
``cudaDeviceSynchronize`` before returning. CUDA nonconvergence raises and
does not publish the failed candidate to the supplied Frame.

``backend_info()`` reports the actual CPU compiler, OpenMP maximum team size
and the team size observed by a parallel region in the calling process.
``cuda_backend_info()`` reports GPU identities, CUDA driver/runtime versions,
current-device free/total memory snapshots, and completed synchronization.
``cuda_synchronize()`` completes work on the current device, for timing or
explicit cleanup boundaries. The CUDA functions exist only on CUDA HF builds;
memory snapshots are not peak-memory measurements.

Cartesian ``STO-3G`` covers H through Ar (Z = 1–18). See the
`HCl example <https://molcrafts.github.io/Atomiverse/tutorial/ch04-basis-sets/#hcl-in-sto-3g>`_.

``basis`` is one of ``MINIX``, ``STO-3G``, ``6-31G``, ``6-31G*``, ``6-31+G*``,
``def2-SVP``, ``def2-mSVP``, ``def2-mTZVP``, ``def2-TZVP``, ``def2-TZVPPD`` (spherical), ``def2-TZVPPD-Cartesian``,
``aug-cc-pVDZ``, ``cc-pVDZ``. Spherical ``def2-mSVP`` covers H–Kr with all electrons
and Rb–La and Hf–Rn with def2-ECP. It selects only the orbital basis and
its core treatment. The functional and dispersion are separate choices.

``xc`` is one of
``LSDA``, ``PBE``, ``PBEsol``, ``RevPBE``, ``RPBE``, ``BLYP``,
``OptB88VdW``, ``B3LYP``, ``PBE0``, ``B2PLYP``, ``CAMB3LYP``, ``PADE``. Molecular RKS and UKS
also accept ``M06-2X`` (54% exact exchange, analytic forces), ``PW86PBE``, ``WB97X`` and
``WB97M`` (without dispersion corrections). For ``WB97M``, ``set_vv10(True)`` adds
the VV10 term of the complete functional. An unsupported name raises
``ValueError`` listing the supported ones — there is no fallback basis or
functional.

For the angular convergence of M06-2X, compare ``method.set_grid("Fine")``
with an unpruned grid such as ``method.set_grid(100, 770)``. The integers
specify radial shells per atom and the exact number of Lebedev points
per shell. Unsupported counts raise ``ValueError`` and leave the grid
unchanged. After a grid change, repeat the SCF before a response solve.

On molecular ``RKS`` and ``UKS``, ``set_exact_exchange(fraction)`` changes
the full-range HF exchange coefficient in energies and analytic forces.
For example, ``ks = atv.scf.RKS("STO-3G", "PBE0")`` followed by
``ks.set_exact_exchange(0.40)`` gives 0.40 HF exchange + 0.75 PBE exchange
+ full PBE correlation. Zero removes full-range HF exchange. Semilocal
weights and any additional long-range term stay fixed. The dimensionless
fraction must be finite and nonnegative. ``ks.set_exact_exchange(None)``
restores the functional default and clears the read-only override
``ks.exact_exchange``. VV10 rejects any override at solve time and custom
XC providers reject positive overrides.

For the original 2008 range-separated hybrid use
``atv.scf.RKS("def2-SVP", xc="WB97X")`` or pass ``xc="WB97X"`` to UKS.
Analytic forces include grid response. Dispersion-corrected variants
are distinct functionals.

Molecular ``xc="OptB88VdW"`` combines optB88 exchange with original PW92
local correlation. It includes no nonlocal vdW-DF
correlation, dispersion correction or exact exchange. Set
``method.set_grid("Fine")`` for the level-3 molecular grid.

For molecular RKS and UKS, ``xc="PW86PBE"`` pairs original PW86 exchange
with PBE correlation. Use ``calc_forces(frame)`` for analytic forces including
the response of the atom-centred grid.

Convergence
-----------

For CPU methods, ``tol`` is the threshold on |dE|, the total-energy change between two
successive iterations [Hartree]. ``converged()`` is True only when that
*and* a second measure are met: the Frobenius norm of the DIIS error matrix
below sqrt(``tol``). DIIS (*direct inversion of the iterative subspace*) is
the standard SCF accelerator; its error matrix measures how far the current
electron density is from self-consistency, so it is the residual of the
loop. ``max_iter`` caps the iteration count — hitting it leaves
``converged()`` False rather than raising, so check it.

Units
-----

``charge`` [e], ``tol`` [Hartree]; ``energy()`` returns Hartree (the atomic
energy unit the solver works in, 1 Ha = 27.211386 eV) while the frame's
``meta["energy"]`` is the same number in eV (the public Frame currency), and
``calc_forces()`` is eV/A. ``calc_forces()`` also writes ``fx`` / ``fy`` / ``fz``
back to the frame, the same write-back contract as MD; ``run()`` does not —
it computes no forces, and a frame's ``fx``/``fy``/``fz`` come back at
whatever they were (zeros for a fresh frame).

Interop
-------

These methods drive their own SCF loop, so they are used directly rather
than through ``single_point`` — but ``single_point(frame, rhf)`` accepts
them for symmetry with the AM1 evaluator and simply calls ``calc_energy``.

Capability gate: the methods exist only on an extension built with the
``hf`` module (``ATV_BUILD_HF=ON``). On one built without it, importing this
module raises ``MissingDomainError`` (an ``ImportError``) naming the flag.
"""

from __future__ import annotations

from atomiverse._binding import _cpp, require_domain

require_domain(__name__, "hf")

from atomiverse import _scf_names
from atomiverse._scf_names import *  # noqa: F403

__all__ = [name for name in vars(_scf_names) if not name.startswith("_")]

if hasattr(_cpp, "QmmmMechanical"):
    QmmmMechanical = _cpp.QmmmMechanical
    __all__.append("QmmmMechanical")

if hasattr(_cpp, "QmmmPolarizable"):
    QmmmPolarizable = _cpp.QmmmPolarizable
    __all__.append("QmmmPolarizable")


class Stability(_cpp.Stability):
    """Analyze the latest converged RHF, ROHF or UHF determinant without rerunning SCF.

    For ROHF, run() returns ROHFStabilityResult with the internal minimum
    in Hartree and its stability flag.
    For UHF, run() returns UHFStabilityResult with the real, complex and
    spin-mixing minima in Hartree and their stability flags.
    """

    def __new__(cls, rhf):
        if isinstance(rhf, _cpp.UHF):
            return _cpp.UHFStability(rhf)
        if isinstance(rhf, _cpp.ROHF):
            return _cpp.ROHFStability(rhf)
        return super().__new__(cls)


class TDA(_cpp.TDA):
    """Tamm-Dancoff response on a retained RHF (CIS) or RKS reference.

    Call the reference's calc_energy(frame) before requesting roots. RKS uses
    RKSTDA for local, GGA and global hybrid functionals.
    """

    def __new__(cls, rhf):
        if isinstance(rhf, _cpp.RKS):
            return _cpp.RKSTDA(rhf)
        return super().__new__(cls)


class CASSCF(_cpp.CASSCF):
    """Optimize the lowest root at the RHF or ROHF spin projection.

    Inactive orbitals are doubly occupied. Only RHF accepts root weights
    or nuclear forces. ROHF returns no orbital curvature. With equal spin
    populations and no weights, convergence uses the largest absolute orbital
    derivative. Otherwise it uses the packed Fock norm (orbital_gradient_norm).
    """

    def __new__(cls, rhf, ncas, nelecas, *args, **kwargs):
        if isinstance(rhf, _cpp.RHF):
            return super().__new__(cls)
        if isinstance(rhf, _cpp.ROHF):
            return _cpp._OpenCASSCF(rhf, ncas, nelecas, *args, **kwargs)
        raise TypeError("CASSCF requires an RHF or ROHF reference")


class MP2(_cpp.MP2):
    """MP2 on RHF, UHF, ROHF or real GHF. Open shells correlate all electrons.

    On ROHF, call set_semicanonical(True) for rotated doubles and unscaled
    singles. The default uses diagonal spin-Fock energies and zero singles.
    With that default and unit spin scales, calc_forces(frame) returns
    central-difference forces in eV/Å and writes the correlated total
    and forces in Frame units.
    """

    def __new__(cls, rhf):
        if isinstance(rhf, _cpp.RHF):
            return super().__new__(cls)
        if isinstance(rhf, _cpp.UHF):
            return _cpp.UMP2(rhf)
        if isinstance(rhf, _cpp.ROHF):
            return _cpp.ROMP2(rhf)
        if isinstance(rhf, _cpp.GHF):
            return _cpp.GMP2(rhf)
        if hasattr(_cpp, "CudaRHF") and isinstance(rhf, CudaRHF):
            return CudaMP2(rhf)
        raise TypeError("MP2 requires an RHF, UHF, ROHF, real GHF or CudaRHF reference")


if hasattr(_cpp, "CudaRHF"):

    class FCI(_cpp.FCI):
        """Full configuration interaction on the supplied RHF reference's backend."""

        def __new__(cls, rhf):
            if isinstance(rhf, CudaRHF):
                return CudaFCI(rhf)
            return super().__new__(cls)

    CudaFCI = _cpp.CudaFCI
    CudaMP2 = _cpp.CudaMP2
    CudaRHF = _cpp.CudaRHF
    CudaRKS = _cpp.CudaRKS
    CudaRTTDHF = _cpp.CudaRTTDHF
    CudaUHF = _cpp.CudaUHF
    CudaUCCSD = _cpp.CudaUCCSD
    cuda_backend_info = _cpp.cuda_hf_backend_info
    cuda_synchronize = _cpp.cuda_hf_synchronize
    __all__ += [
        "CudaFCI",
        "CudaMP2",
        "CudaRHF",
        "CudaRKS",
        "CudaRTTDHF",
        "CudaUCCSD",
        "CudaUHF",
        "cuda_backend_info",
        "cuda_synchronize",
    ]
