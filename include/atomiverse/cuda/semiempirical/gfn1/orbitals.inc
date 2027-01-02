void retrieve_orbitals_();
void on_controls_changed_() override { invalidate_results(); }
// Occupations followed by levels [eV], retrieved in one transfer.
std::vector<double> orbitals_;
std::size_t n_alpha_ = 0;
