public:
/// @brief Couple the molecular dipole to a uniform field at the input origin.
/// Changing the field clears results. Zero restores the field-free Hamiltonian.
/// @param field Finite Cartesian components [Eh/(e Bohr)].
void set_electric_field(const std::array<double, 3>& field);
/// @brief Applied electric field.
/// @return Cartesian components [Eh/(e Bohr)].
[[nodiscard]] const std::array<double, 3>& electric_field() const { return electric_field_; }

private:
std::array<double, 3> electric_field_{};
