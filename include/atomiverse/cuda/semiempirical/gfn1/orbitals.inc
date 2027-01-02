public:
/// @brief Spin-summed occupations in ascending orbital energy order.
/// @return Electrons per orbital, valid until the next evaluation.
[[nodiscard]] std::span<const double> last_occupations() const { return occupations_; }

private:
void retrieve_orbitals_();
std::vector<double> occupations_;
