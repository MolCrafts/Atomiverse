#include "atomiverse/cuda/potentials/gb_obc1.cuh"
#include "internal/gb_obc.cuh"

namespace ATV::cuda {
GbObc1::GbObc1(std::vector<double> radii, std::vector<double> scales, Mode mode,
               double cutoff, double solute, double solvent, double gamma)
    : model_(std::move(radii), std::move(scales), mode, cutoff, solute, solvent,
             gamma, "GbObc1") {}
GbObc1::~GbObc1() = default;
GbObc1::GbObc1(GbObc1&&) noexcept = default;
void GbObc1::destroy(const DestroyContext&) { state_.reset(); }

void GbObc1::build(const BuildContext& ctx) {

    state_ = std::make_unique<internal::ObcState>();
    state_->build<true>(*this, ctx);
}
void GbObc1::launch(const LaunchContext& ctx) {
    state_->launch<true>(*this, ctx);
}
void GbObc1::on_retrieve(const BuildContext& ctx) {
    state_->retrieve(*this, "GbObc1", ctx);
}
} // namespace ATV::cuda
