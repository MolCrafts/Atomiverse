/// @return Fixed spin multiplicity 2S+1.
[[nodiscard]] int multiplicity() const { return multiplicity_; }
/// @brief Set the on-site collinear spin interaction for a 3ob molecule.
/// @param w_ha Spin constants by element [Ha].
/// @param shell_resolved Use full shell matrices for open shells. Closed-shell triplet response
///        requires atomic constants (false) and leaves the ground state unchanged.
void set_spin(std::vector<basis_data::DftbSpinConstant> w_ha, bool shell_resolved = false);
/// @return Supplied spin constants [Ha].
[[nodiscard]] const auto& spin_w_ha() const { return spin_w_ha_; }
/// @return Whether s and p spin populations are mixed separately.
[[nodiscard]] bool shell_resolved_spin() const { return shell_resolved_spin_; }
/// @return Atomic Mulliken alpha minus beta populations [e] in frame order.
[[nodiscard]] const std::vector<double>& last_mulliken_spin() const { return last_spin_; }
