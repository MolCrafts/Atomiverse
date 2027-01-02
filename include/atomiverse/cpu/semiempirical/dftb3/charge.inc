/// @brief DFTB3.
/// @param sk_set Slater–Koster parameter set: ThreeOb as an isolated
///        cluster, or MioSketch in its image sum. MioSketch with the 3ob
///        \(U^{\mathrm d}\) mixes two sets and matches no published
///        parameterization.
/// @param charge Net molecular charge [e]. Positive removes electrons.
/// @param multiplicity Spin multiplicity 2S+1, dimensionless.
explicit DFTB3(DftbSkSet sk_set, int charge = 0, int multiplicity = 1);

/// @brief Select a 3ob cluster or three-dimensional lattice with Ewald SCC.
/// @param sk_set Slater–Koster set.
/// @param boundary Spatial boundary. MioSketch only accepts lattice.
/// @param charge Net charge [e]. A ThreeOb cluster must retain a positive
///        electron count within the basis capacity. A lattice requires zero.
/// @param multiplicity Spin multiplicity 2S+1, consistent with the electron count.
///        A lattice requires a singlet.
DFTB3(DftbSkSet sk_set, DftbBoundary boundary, int charge = 0, int multiplicity = 1);

/// @return Net molecular charge [e].
[[nodiscard]] int charge() const { return charge_; }

/// @brief Use the published derivatives for a neutral restricted 3ob molecule.
/// @param sk_set ThreeOb parameter set.
/// @param electronic_temperature Fermi temperature [K], finite and nonnegative.
DFTB3(DftbSkSet sk_set, double electronic_temperature);

/// @brief Fill a restricted 3ob molecule at fixed net charge.
/// @param sk_set ThreeOb parameter set.
/// @param charge Net charge [e]. Positive removes electrons. The count must remain positive and even.
/// @param electronic_temperature Finite, nonnegative temperature [K]. Use a floating-point
///        value to distinguish temperature from integer spin multiplicity.
DFTB3(DftbSkSet sk_set, int charge, std::floating_point auto electronic_temperature);

/// @brief Fill molecular orbitals at fixed charge and multiplicity.
/// @param sk_set ThreeOb parameter set.
/// @param charge Net charge [e].
/// @param multiplicity Spin multiplicity 2S+1.
/// @param electronic_temperature Temperature [K]. Open shells keep integer occupations at 0 K.
DFTB3(DftbSkSet sk_set, int charge, int multiplicity, double electronic_temperature);
