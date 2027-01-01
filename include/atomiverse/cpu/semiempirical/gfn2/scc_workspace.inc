private:
void clear_results_() override;
void before_neighbor_wrap(const Frame& frame) const override;
[[nodiscard]] std::optional<double> native_neighbor_cutoff_(Frame& frame) const override;
void prepare_basis_(const BuildContext& ctx);
void evaluate_with_rows_(const LaunchContext& ctx, const LaunchContext& rows);
struct SolveOut;
struct Evaluation;
std::shared_ptr<Evaluation> evaluation_;

linalg::RealMatrix cholesky_;
std::vector<double> off_diagonal_, reflectors_, work_;
std::vector<int> iwork_;
linalg::RealMatrix overlap_, core_, density_;
struct Moments
{
    std::vector<double> q;                 // physical charge [e]
    std::vector<std::array<double, 3>> mu; // [e·Bohr]
    std::vector<std::array<double, 6>> th; // packed [e·Bohr²]
};
Moments input_, output_;
std::vector<std::array<double, 3>> dip_, vmu_;
std::vector<std::array<double, 6>> quad_, vth_;
std::vector<double> dn_in_, dn_, vsh_, vq_, dEdq_d4_, packed_;
double scc_residual_ = 0;
int charge_;
int multiplicity_;
DftbBoundary boundary_;
double spin_scale_;
std::array<double, 3> electric_field_{};
