private:
friend class cpu::internal::FrameEvaluation<GFN2>;
void invalidate_results() noexcept override { clear_results_(); }
// Both AO axes and the untagged atomic results follow the input Frame.
[[nodiscard]] bool requires_stable_rows() const override { return true; }
void clear_results_() noexcept override;
void on_controls_changed_() override { clear_results_(); }
void before_neighbor_wrap(const Frame& frame) const override;
[[nodiscard]] std::optional<double> native_neighbor_cutoff_(Frame& frame) const override;
void prepare_basis_(const BuildContext& ctx);
void evaluate_with_rows_(const LaunchContext& ctx, const LaunchContext& rows);
[[nodiscard]] bool uses_cpcmx_() const { return solvation_ && std::holds_alternative<CPCMX>(*solvation_); }
std::optional<Solvation> solvation_;
double solvation_ev_ = 0;
double gas_ev_ = std::numeric_limits<double>::quiet_NaN();
double screened_ev_ = std::numeric_limits<double>::quiet_NaN();
struct SolveOut;
struct Evaluation;
std::shared_ptr<Evaluation> evaluation_;

linalg::RealMatrix cholesky_;
std::vector<double> off_diagonal_, reflectors_, work_;
std::vector<int> iwork_;
linalg::RealMatrix overlap_, core_, density_;
bool density_complete_ = false;
// Retain the orbitals across destroy() for on-demand density projections.
linalg::RealMatrix alpha_, beta_;
std::vector<int> ao_atom_;
int n_paired_ = 0, n_occ_ = 0;
struct Moments
{
    std::vector<double> q;                 // physical charge [e]
    std::vector<std::array<double, 3>> mu; // [e·Bohr]
    std::vector<std::array<double, 6>> th; // packed [e·Bohr²]
};
Moments input_, output_;
void require_molecular_result_() const;
std::array<double, 3> molecular_dipole_{};
std::array<double, 6> molecular_quadrupole_{};
std::vector<std::array<double, 3>> dip_, vmu_;
std::vector<std::array<double, 6>> quad_, vth_;
std::vector<double> dn_in_, dn_, vsh_, vq_, dEdq_d4_, packed_;
double scc_residual_ = 0;
int charge_;
int multiplicity_;
DftbBoundary boundary_;
double spin_scale_;
double electronic_temperature_;
std::vector<double> orbital_energies_, beta_orbital_energies_;
std::vector<double> occupations_, alpha_occupations_, beta_occupations_;
double entropy_ = 0, internal_energy_ = 0;
std::array<double, 3> electric_field_{};
