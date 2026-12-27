#include "atomiverse/cuda/potentials/gb_obc2.cuh"
#include "internal/gb_obc.cuh"

namespace ATV::cuda {
GbObc2::GbObc2(std::vector<double> radii, std::vector<double> scales, Mode mode,
               double cutoff, double solute, double solvent, double gamma)
    : model_(std::move(radii), std::move(scales), mode, cutoff, solute, solvent,
             gamma, "GbObc2") {}
GbObc2::~GbObc2() = default;
GbObc2::GbObc2(GbObc2&&) noexcept = default;
void GbObc2::destroy(const DestroyContext&) { state_.reset(); }

void GbObc2::build(const BuildContext& ctx) {

    state_ = std::make_unique<internal::ObcState>();
    state_->build<false>(*this, ctx);
}
void GbObc2::launch(const LaunchContext& ctx) {
    state_->launch<false>(*this, ctx);
}
void GbObc2::on_retrieve(const BuildContext& ctx) {
    state_->retrieve(*this, "GbObc2", ctx);
}
} // namespace ATV::cuda
