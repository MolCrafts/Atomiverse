/// @file benchmarks/perf/semiempirical/nddo_resident.cuh
/// @brief The same resident water cluster and motion for NDDO energies and forces.
#pragma once

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "nddo_water.h"

namespace atv_perf::nddo_resident
{
using namespace ATV;

inline double free_device_bytes()
{
    std::size_t free = 0;
    std::size_t total = 0;
    ATV_CUDA_CHECK(cudaMemGetInfo(&free, &total));
    return static_cast<double>(free);
}

static __global__ void moving_geometry_kernel(cuda::Frame frame, int waters, int step)
{
    const int w = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (w >= waters)
        return;
    frame.atoms.x[3 * w + 1] = .96 + 4 * (w % 4) + .002 * sin(.2 * step);
    frame.atoms.y[3 * w + 2] = .93 + 4 * ((w / 4) % 4) + .002 * sin(.17 * step);
    const int layer = w / 16;
    frame.atoms.z[3 * w + 2] = .1 + 4 * layer + .001 * sin(.11 * step);
}

/// Writes the geometry of step `step` of the moving sequence on the device;
/// only the scalar step crosses the launch boundary.
class MovingGeometry final : public cuda::Component
{
  public:
    void advance() { ++step_; }
    [[nodiscard]] int step() const { return step_; }
    [[nodiscard]] std::string name() const override { return "benchmark_moving_geometry"; }
    void launch(const cuda::LaunchContext& ctx) override
    {
        const int waters = ctx.frame.n_atoms() / 3;
        moving_geometry_kernel<<<(waters + 31) / 32, 32, 0, static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            ctx.frame, waters, step_);
        ATV_CUDA_CHECK(cudaGetLastError());
    }

  private:
    int step_ = 0;
};

/// Benchmark-only composition of the Evaluate lifecycle: setup once, many
/// mounted steps, teardown once. The production Evaluate stays one pass.
class ResidentEvaluate final : public cuda::Evaluate
{
  public:
    explicit ResidentEvaluate(int waters)
    {
        set_units("metal");
        // At most four waters in x and y and 16 per layer, on a 4 Angstrom grid.
        const int layers = (waters + 15) / 16;
        set_neighbor(cuda::NeighborList{4.0 * (6 + layers), 0.});
    }
    void measure(Session& s, cpu::Frame& frame, MovingGeometry& geometry, BigInt steps)
    {
        try
        {
            setup_pass(frame);
            BigInt index = 0;
            s.warmup([&] {
                for (int i = 0; i < nddo_water::kWarmCalls; ++i)
                    step_once(index++);
            });
            s.metric("device_free_live_bytes", free_device_bytes(), "bytes");
            s.measure(static_cast<double>(steps), "step", [&] {
                for (BigInt k = 0; k < steps; ++k)
                {
                    geometry.advance();
                    step_once(index++);
                }
            });
            teardown_pass(frame);
        }
        catch (...)
        {
            // Release the acquired components before the borrowed method is
            // destroyed; keep the original failure.
            try
            {
                this->backend_->shutdown();
            }
            catch (...) // NOLINT(bugprone-empty-catch): the first failure is the one to report
            {
            }
            throw;
        }
    }
};

// The SCF stopping criteria are shared by the two backends. Check every
// component to 1e-9 relative, with floors of 1e-9 eV, e and eV/Angstrom.
inline void check_resident(Session& s, const nddo_water::Result& result, const nddo_water::Result& reference)
{
    nddo_water::check_twin(s, result, reference);
    if (result.forces_ev_a.size() != reference.forces_ev_a.size())
        throw std::runtime_error("Resident NDDO and the CPU reference returned different force counts");
    auto scaled = [](double a, double b) { return std::abs(a - b) / std::max(1., std::abs(b)); };
    double worst = scaled(result.total_energy_ev, reference.total_energy_ev);
    for (std::size_t i = 0; i < reference.mulliken_charges.size(); ++i)
        worst = std::max(worst, scaled(result.mulliken_charges[i], reference.mulliken_charges[i]));
    for (std::size_t i = 0; i < reference.forces_ev_a.size(); ++i)
        worst = std::max(worst, scaled(result.forces_ev_a[i], reference.forces_ev_a[i]));
    s.check_cpu_twin("maximum_scaled_error", worst, 0., 1e-9, 0., "1",
                     "Largest scaled error in E, q and requested forces at the final geometry");
}
} // namespace atv_perf::nddo_resident
