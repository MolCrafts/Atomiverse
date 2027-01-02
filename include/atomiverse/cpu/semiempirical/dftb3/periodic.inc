/// @brief Use Fermi occupations in every molecular SCC step.
/// @param sk_set ThreeOb parameter set.
/// @param boundary Must be cluster.
/// @param electronic_temperature Temperature [K]. At zero, degenerate frontier levels share electrons equally.
DFTB3(DftbSkSet sk_set, DftbBoundary boundary, double electronic_temperature);

using Sampling = std::variant<ATV::electronic::MonkhorstPack, ATV::electronic::KPointList>;
/// @brief Set the Brillouin-zone quadrature for a periodic 3ob cell at zero temperature.
/// @param sampling Regular mesh or explicit fractional coordinates with nonnegative relative weights.
void set_k_points(Sampling sampling);
/// @return Configured sampling, defaulting to Γ alone.
[[nodiscard]] const Sampling& k_points() const;
