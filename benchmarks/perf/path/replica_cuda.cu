#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/path/path_driver.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "replica.h"

namespace {
using namespace ATV;
namespace gpu = ATV::cuda;
__global__ void advance(gpu::ReplicaBand band, const long long* step, int n,
                        int budget) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || *step + 1 == budget)
        return;
    auto& a = band.frames[blockIdx.y + 1].atoms;
    auto x = gpu::load_position(a.x, a.x_corr, i);
    gpu::store_position(a.x, a.x_corr, i,
                        x + .25 * gpu::decode_force<gpu::force_t>(a.fx[i]));
}
class InteriorStep final : public gpu::Optimizer, public gpu::BandOperation {
    int atoms_, budget_;

  public:
    InteriorStep(int atoms, int budget) : atoms_(atoms), budget_(budget) {}
    std::string name() const override { return "interior_step"; }
    bool graph_capturable() const override { return true; }
    void launch(const gpu::LaunchContext& ctx) override {
        auto band = *ctx.runtime.replicas;
        advance<<<dim3((atoms_ - 1) / 256 + 1, band.size - 2), 256, 0,
                  static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            band, ctx.runtime.device_step, atoms_, budget_);
    }
};
} // namespace
namespace {
ATV_PERF_CASE(s, {"path.replica-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "Harmonic replica band",
                  {"linear"}}) {
    gpu::PathDriver driver;
    driver.set_evaluator(gpu::BondHarmonic{{.5}, {1.}});
    measure_band<InteriorStep>(s, driver);
}
} // namespace
