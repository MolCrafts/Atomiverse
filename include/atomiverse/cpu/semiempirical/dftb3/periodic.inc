/// @brief Use Fermi occupations in every restricted 3ob SCC step.
/// @param sk_set ThreeOb parameter set.
/// @param boundary Cluster or neutral lattice. Lattice points share one chemical potential.
/// @param electronic_temperature Temperature [K]. At zero, degenerate frontier levels share electrons equally.
DFTB3(DftbSkSet sk_set, DftbBoundary boundary, double electronic_temperature);

/// @brief Use Fermi occupations at fixed charge in every restricted 3ob SCC step.
/// @param sk_set ThreeOb parameter set.
/// @param boundary Cluster or neutral lattice.
/// @param charge Net charge [e], subject to the restricted orbital capacity.
/// @param electronic_temperature Finite, nonnegative temperature [K].
DFTB3(DftbSkSet sk_set, DftbBoundary boundary, int charge, std::floating_point auto electronic_temperature);

/// @brief Fill each spin spectrum with its own chemical potential for open shells.
/// @param sk_set ThreeOb parameter set.
/// @param boundary Cluster or neutral, spin-unpolarized lattice.
/// @param charge Net charge [e], zero for a lattice.
/// @param multiplicity Spin multiplicity 2S+1, one for a lattice.
/// @param electronic_temperature Temperature [K], finite and nonnegative.
DFTB3(DftbSkSet sk_set, DftbBoundary boundary, int charge, int multiplicity, double electronic_temperature);

using Sampling = std::variant<ATV::electronic::MonkhorstPack, ATV::electronic::KPointList>;
/// @brief Set the Brillouin-zone quadrature for a periodic 3ob cell.
/// @param sampling Regular mesh or explicit fractional coordinates with nonnegative relative weights.
void set_k_points(Sampling sampling);
/// @return Configured sampling, defaulting to Γ alone.
[[nodiscard]] const Sampling& k_points() const;
