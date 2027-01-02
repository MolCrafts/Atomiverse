public:
/// @brief GFN1-xTB.
/// @param charge Net molecular charge [e].
/// @param multiplicity Spin multiplicity 2S+1. The unpaired count must fit the valence electrons and holes.
/// @param electronic_temperature Finite, nonnegative electronic temperature [K].
explicit GFN1(int charge = 0, int multiplicity = 1, double electronic_temperature = 0);

/// @brief Net molecular charge, which is subtracted from the valence
///        electron count.
/// @return Charge [e].
[[nodiscard]] int charge() const { return charge_; }
/// @brief Spin multiplicity.
/// @return 2S+1 (dimensionless).
[[nodiscard]] int multiplicity() const { return multiplicity_; }
/// @brief Electronic temperature. At or below 0.1 K the filling is integer.
/// @return Temperature [K].
[[nodiscard]] double electronic_temperature() const { return electronic_temperature_; }

private:
int charge_;
int multiplicity_;
double electronic_temperature_;
