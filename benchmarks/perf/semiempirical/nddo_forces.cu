/// @file benchmarks/perf/semiempirical/nddo_forces.cu
/// @brief CUDA complete NDDO force calls on distorted water clusters
///        (AM1, RM1, MNDO, PM3; --size = waters, default 16), each checked
///        against the same-settings CPU result (and, for the monomer, the
///        OpenMOPAC pins).
///
/// semiempirical.nddo-forces.cold (warm_e2e): each sample constructs a fresh
/// CUDA method and calls forces(): device solve plus host publication of E,
/// q and F. CUDA context start-up is outside every sample.
/// semiempirical.nddo-forces.resident (steady_loop): a benchmark-only
/// Evaluate author component keeps the method mounted on one device Frame;
/// a sample is --steps complete mounted steps. In moving mode a device
/// component writes the prescribed geometry inside the step. E, q and F are
/// downloaded and checked only after the samples.
///
/// Requires FP64 storage, work and CUDA precision (CMake gates the file).
#include <memory>
#include <vector>

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/semiempirical/am1_solver.h"
#include "atomiverse/cpu/semiempirical/mndo_solver.h"
#include "atomiverse/cpu/semiempirical/pm3_solver.h"
#include "atomiverse/cpu/semiempirical/rm1_solver.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/semiempirical/am1_solver.cuh"
#include "atomiverse/cuda/semiempirical/mndo_solver.cuh"
#include "atomiverse/cuda/semiempirical/pm3_solver.cuh"
#include "atomiverse/cuda/semiempirical/rm1_solver.cuh"
#include "nddo_water.h"

static_assert(sizeof(ATV::StorageReal) == sizeof(double)
                  && sizeof(ATV::WorkReal) == sizeof(double),
              "the NDDO perf cases need ATV_REAL_STORAGE=ATV_REAL_WORK=double");

namespace {
using namespace ATV;
using namespace atv_perf;

template <class F>
void with_cuda_method(std::string_view method, F&& f) {
    nddo_water::with_method<cuda::semiempirical::AM1, cuda::semiempirical::RM1,
                            cuda::semiempirical::MNDO,
                            cuda::semiempirical::PM3>(method, f);
}

/// The same-settings CPU result at @p frame's geometry (untimed).
nddo_water::Result cpu_twin(std::string_view method, cpu::Frame frame) {
    nddo_water::Result out;
    nddo_water::with_method<cpu::semiempirical::AM1, cpu::semiempirical::RM1,
                            cpu::semiempirical::MNDO, cpu::semiempirical::PM3>(
        method, [&]<class M>() {
            M m(0, 1, nddo_water::kMaxIter, nddo_water::kDensityTol,
                nddo_water::kEnergyTolEv);
            out = m.forces(frame);
        });
    return out;
}

void require_fp64() {
    if (cuda::kPrecisionMode != cuda::PrecisionMode::Double)
        throw UsageError("the NDDO perf cases need ATV_CUDA_PREC_MODE=double");
}

double free_device_bytes() {
    std::size_t free = 0, total = 0;
    ATV_CUDA_CHECK(cudaMemGetInfo(&free, &total));
    return static_cast<double>(free);
}

ATV_PERF_CASE(s, {"semiempirical.nddo-forces.cold",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "CUDA NDDO forces(): fresh method per call, water clusters",
                  {"am1", "rm1", "mndo", "pm3"},
                  0.03,
                  1e-5}) {
    require_fp64();
    nddo_water::require_single_thread(s);
    const int waters = s.size(16);
    auto frame = nddo_water::water_cluster(waters);
    const auto method = nddo_water::method_of(s.variant());
    const auto twin = cpu_twin(method, frame);
    with_cuda_method(method, [&]<class M>() {
        auto fresh = [] {
            return std::make_unique<M>(0, 1, nddo_water::kMaxIter,
                                       nddo_water::kDensityTol,
                                       nddo_water::kEnergyTolEv);
        };
        s.warmup([&] { fresh()->forces(frame); });
        s.metric("device_free_before_bytes", free_device_bytes(), "bytes");
        std::vector<std::unique_ptr<M>> methods; // destruction is not timed
        methods.reserve(static_cast<std::size_t>(s.repeats()));
        s.measure(1, "call", [&] {
            methods.push_back(fresh());
            methods.back()->forces(frame);
        });
        s.metric("device_free_live_bytes", free_device_bytes(), "bytes");
        const auto result = methods.back()->last_result();
        double iterations = 0;
        for (const auto& m : methods)
            iterations += m->last_result().iterations;
        methods.clear();
        s.metric("device_free_after_bytes", free_device_bytes(), "bytes");
        s.metric("scf_iterations", iterations, "count");
        nddo_water::check_publication(result, frame);
        nddo_water::check_twin(s, result, twin);
        if (waters == 1)
            nddo_water::check_pin(s, result, method);
    });
}

__global__ void moving_geometry_kernel(cuda::Frame frame, int waters,
                                       int step) {
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= waters)
        return;
    frame.atoms.x[3 * w + 1] = .96 + 4 * (w % 4) + .002 * sin(.2 * step);
    frame.atoms.y[3 * w + 2] = .93 + 4 * ((w / 4) % 4) + .002 * sin(.17 * step);
    frame.atoms.z[3 * w + 2] = .1 + 4 * (w / 16) + .001 * sin(.11 * step);
}

/// Writes the geometry of step `step` of the moving sequence on the device;
/// only the scalar step crosses the launch boundary.
class MovingGeometry final : public cuda::Component {
  public:
    int step = 0;
    std::string name() const override { return "benchmark_moving_geometry"; }
    void launch(const cuda::LaunchContext& ctx) override {
        const int waters = ctx.frame.n_atoms() / 3;
        moving_geometry_kernel<<<(waters + 31) / 32, 32, 0,
                                 static_cast<cudaStream_t>(
                                     ctx.runtime.stream)>>>(ctx.frame, waters,
                                                            step);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
};

__global__ void count_scf_iteration(long long* counter) { ++*counter; }

/// Counts SCF iterations on the device: a stage of the device-decided SCF
/// loop graph, so the count is read once outside the timed samples.
class Iterations final : public cuda::Component {
  public:
    ~Iterations() override { cudaFree(counter_); }
    std::string name() const override { return "benchmark_iteration_count"; }
    bool graph_capturable() const override { return true; }
    void build(const cuda::BuildContext&) override {
        if (counter_)
            return;
        ATV_CUDA_CHECK(cudaMalloc(&counter_, sizeof(long long)));
        ATV_CUDA_CHECK(cudaMemset(counter_, 0, sizeof(long long)));
    }
    void launch(const cuda::LaunchContext& ctx) override {
        count_scf_iteration<<<1, 1, 0,
                              static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            counter_);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    /// Iterations so far (synchronizes: call outside the timed loop).
    long long count() const {
        long long value = 0;
        if (counter_)
            ATV_CUDA_CHECK(cudaMemcpy(&value, counter_, sizeof(long long),
                                      cudaMemcpyDeviceToHost));
        return value;
    }

  private:
    long long* counter_ = nullptr;
};

/// Benchmark-only composition of the Evaluate lifecycle: setup once, many
/// mounted steps, teardown once. The production Evaluate stays one pass.
class ResidentEvaluate final : public cuda::Evaluate {
  public:
    void measure(Session& s, cpu::Frame& frame, Iterations& iterations,
                 MovingGeometry& geometry, BigInt steps) {
        try {
            setup_pass(frame);
            BigInt index = 0;
            s.warmup([&] {
                for (int i = 0; i < nddo_water::kWarmCalls; ++i)
                    step_once(index++);
            });
            s.metric("device_free_live_bytes", free_device_bytes(), "bytes");
            const long long before = iterations.count();
            s.measure(static_cast<double>(steps), "step", [&] {
                for (BigInt k = 0; k < steps; ++k) {
                    ++geometry.step;
                    step_once(index++);
                }
            });
            const long long done = iterations.count() - before;
            if (done < steps)
                throw std::runtime_error(
                    "resident steps executed fewer SCF checks than steps");
            s.metric("scf_iterations", static_cast<double>(done), "count");
            teardown_pass(frame);
        } catch (...) {
            // Release the acquired components before the borrowed method is
            // destroyed; keep the original failure.
            try {
                this->backend_->shutdown();
            } catch (...) {
            }
            throw;
        }
    }
};

ATV_PERF_CASE(
    s, {"semiempirical.nddo-forces.resident",
        Backend::cuda,
        Scope::steady_loop,
        "CUDA NDDO in a resident Evaluate loop, fixed or moving geometry",
        {"am1-fixed", "am1-moving", "rm1-fixed", "rm1-moving", "mndo-fixed",
         "mndo-moving", "pm3-fixed", "pm3-moving"},
        0.03,
        1e-6}) {
    require_fp64();
    nddo_water::require_single_thread(s);
    const int waters = s.size(16);
    const BigInt steps = s.steps(20);
    const bool move = nddo_water::moving(s.variant());
    const auto method = nddo_water::method_of(s.variant());
    auto frame = nddo_water::water_cluster(waters);
    s.metric("device_free_before_bytes", free_device_bytes(), "bytes");
    with_cuda_method(method, [&]<class M>() {
        Iterations iterations;
        MovingGeometry geometry;
        M m(0, 1, nddo_water::kMaxIter, nddo_water::kDensityTol,
            nddo_water::kEnergyTolEv);
        m.on(ATV::nddo::Phase::check).add_ref(iterations, 100);
        ResidentEvaluate outer;
        outer.set_units("metal"); // NDDO publishes eV and eV/Å
        if (move)
            outer.on(evaluate::Phase::prepare).add_ref(geometry);
        outer.on(evaluate::Phase::evaluate).add_ref(m);
        outer.build();
        outer.measure(s, frame, iterations, geometry, steps);
        const auto result = m.last_result(); // downloaded after the samples
        m.shutdown();
        s.metric("device_free_after_bytes", free_device_bytes(), "bytes");
        nddo_water::check_publication(result, frame);
        auto at = nddo_water::water_cluster(waters);
        if (move)
            nddo_water::moving_geometry(at, geometry.step);
        nddo_water::check_twin(s, result, cpu_twin(method, at));
        if (waters == 1 && !move)
            nddo_water::check_pin(s, result, method);
    });
}

} // namespace
