#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/path/path_driver.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "band.h"

namespace {
namespace gpu = ATV::cuda;
struct Sample {
    double xyz[6], force[6], parameter;
    SystemScalars scalars;
    TagInt tags[2];
    int image;
    bool flag;
};

__global__ void advance(gpu::ReplicaBand band, const long long* iteration,
                        int budget, bool relax, bool perturb, Sample* samples) {
    int j = threadIdx.x;
    auto s = *iteration;
    auto& row = samples[s * band.size + j];
    auto& frame = band.frames[j];
    auto& a = frame.atoms;
    if (band.steps[j] != (s == 0 ? -1 : j) || frame.box[0] != 32)
        asm("trap;");
    if (s == 0)
        band.steps[j] = j;
    row.image = band.steps[j];
    row.parameter = band.parameters[j];
    row.scalars = *frame.scalars;
    double peak = 0;
    for (int i = 0; i < 2; ++i) {
        row.tags[i] = a.tag[i];
        a.vx[i] = a.vy[i] = a.vz[i] = j + 1;
        row.xyz[3 * i] = gpu::load_position(a.x, a.x_corr, i);
        row.xyz[3 * i + 1] = gpu::load_position(a.y, a.y_corr, i);
        row.xyz[3 * i + 2] = gpu::load_position(a.z, a.z_corr, i);
        row.force[3 * i] = gpu::decode_force<gpu::force_t>(a.fx[i]);
        row.force[3 * i + 1] = gpu::decode_force<gpu::force_t>(a.fy[i]);
        row.force[3 * i + 2] = gpu::decode_force<gpu::force_t>(a.fz[i]);
        for (int k = 0; k < 3; ++k)
            peak = fmax(peak, fabs(row.force[3 * i + k]));
    }
    row.flag = relax && (j == 0 || j == band.size - 1 || peak <= 0.125);
    band.converged[j] = row.flag;
    if (s + 1 == budget)
        return;
    double q;
    if (s == 0 && j == 2 && perturb)
        q = 2;
    else if (relax && !row.flag)
        q = 0.5 * (1 + row.xyz[3]);
    else
        return;
    gpu::store_position(a.x, a.x_corr, 1, q);
    gpu::store_position(a.y, a.y_corr, 1, 2 * q);
    gpu::store_position(a.z, a.z_corr, 1, 2 * q);
}

class HarmonicStep final : public gpu::Optimizer, public gpu::BandOperation {
    Sample* device_{};
    int budget_;
    bool relax_, perturb_;

  public:
    std::vector<Sample> samples;
    HarmonicStep(std::string_view mode, int budget, int count)
        : budget_(budget),
          relax_(mode == "relax" || mode == "budget" || mode == "backslide"),
          perturb_(mode == "identity" || mode == "interior"
                   || mode == "backslide"),
          samples(count * budget) {}
    std::string name() const override { return "harmonic_step"; }
    bool graph_capturable() const override { return true; }
    void build(const gpu::BuildContext&) override {
        ATV_CUDA_CHECK(
            gpu::device_malloc(&device_, samples.size() * sizeof(Sample)));
    }
    void launch(const gpu::LaunchContext& ctx) override {
        auto band = *ctx.runtime.replicas;
        advance<<<1, band.size, 0,
                  static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            band, ctx.runtime.device_step, budget_, relax_, perturb_, device_);
    }
    void on_retrieve(const gpu::BuildContext&) override {
        ATV_CUDA_CHECK(cudaMemcpy(samples.data(), device_,
                                  samples.size() * sizeof(Sample),
                                  cudaMemcpyDeviceToHost));
    }
    void destroy(const gpu::DestroyContext&) override {
        ATV_CUDA_CHECK(cudaFree(device_));
    }
};

void observe(const char* label, int budget, cpu::Frame initial,
             const cpu::ReplicaExpansion& expansion) {
    int m = expansion.n_replicas();
    HarmonicStep step(label, budget, m);
    gpu::PathDriver driver;
    driver.set_units("metal");
    driver.enable_profiling(ProfileLevel::off);
    driver.set_evaluator(gpu::BondHarmonic{{0.5}, {3.0}});
    driver.on(Phase::search_direction).add_ref(step, 0);
    driver.build();
    int iterations = driver.run(initial, expansion, budget);
    bool converged = true;
    cpu::Frame snapshot(2);
    for (int s = 0; s < iterations; ++s) {
        converged = true;
        for (int j = 0; j < m; ++j) {
            auto& row = step.samples[s * m + j];
            snapshot.meta.get(kEnergy) = row.scalars.energy;
            for (int k = 0; k < 6; ++k) {
                snapshot.meta.get(kStress)[k] = row.scalars.stress[k];
                snapshot.span(positions[k % 3])[k / 3] = row.xyz[k];
            }
            std::copy_n(row.tags, 2, snapshot.span(kAtom_tag).data());
            print_state(label, row.image, snapshot);
            std::printf(",\"step\":%d,\"parameter\":%.17g,\"force\":[", s,
                        row.parameter);
            for (int k = 0; k < 6; ++k)
                std::printf("%s%.17g", k ? "," : "", row.force[k]);
            std::printf("],\"flag\":%s}\n", row.flag ? "true" : "false");
            converged &= row.flag;
        }
    }
    if (driver.converged() != converged)
        throw std::runtime_error("incorrect collective status");
    report(label, iterations, initial);
}
} // namespace
int main() { cases(observe); }
