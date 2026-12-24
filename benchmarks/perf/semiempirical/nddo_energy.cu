/// @file benchmarks/perf/semiempirical/nddo_energy.cu
/// @brief CUDA NDDO energy-and-charge calls (method run(), no forces) on
///        the distorted water clusters of nddo_water.h (AM1, RM1; --size
///        waters, default 16; FP64, one host thread).
///
/// semiempirical.nddo-energy.cold (warm_e2e): each sample constructs a fresh
/// CUDA method and calls run(): device solve plus host publication of E and
/// q. CUDA context start-up is outside every sample.
/// semiempirical.nddo-energy.warm (steady_loop): one method, kWarmCalls
/// untimed calls per --warmup, then --steps calls per sample (accepted
/// density reused).
/// semiempirical.nddo-energy.resident (steady_loop): a benchmark-only
/// Evaluate author component keeps the method mounted on one device Frame
/// and requests energy without forces or stress; a sample is --steps
/// complete mounted steps. E and q are downloaded after the samples.
/// Checks: E and q against the same-settings CPU run() and, for the
/// monomer, the OpenMOPAC pins; the charges sum to zero.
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

/// The same-settings CPU energy call at @p frame's geometry (untimed).
nddo_water::Result cpu_twin(std::string_view method, cpu::Frame frame) {
    nddo_water::Result out;
    nddo_water::with_method<cpu::semiempirical::AM1, cpu::semiempirical::RM1,
                            cpu::semiempirical::MNDO, cpu::semiempirical::PM3>(
        method, [&]<class M>() {
            M m(0, 1, nddo_water::kMaxIter, nddo_water::kDensityTol,
                nddo_water::kEnergyTolEv);
            out = m.run(frame);
        });
    return out;
}

void require_fp64() {
    if (cuda::kPrecisionMode != cuda::PrecisionMode::Double)
        throw UsageError("the NDDO perf cases need ATV_CUDA_PREC_MODE=double");
}

/// The monomer pins without the forces (an energy call publishes none).
void check_pin_energy(Session& s, const nddo_water::Result& r,
                      std::string_view method) {
    const auto& p = nddo_water::pin(method);
    const std::string source = "OpenMOPAC 23.2.5 " + std::string(method)
                               + " distorted water, tools/tb_oracle/inputs/"
                                 "mopac/live-23.2.5";
    s.check_oracle("mopac_energy", r.total_energy_ev, p.energy_ev, 1e-6, 0.0,
                   "eV", source);
    nddo_water::check_vector(s, "mopac_max_charge", true, r.mulliken_charges,
                             p.charges, 1e-7, "e", source);
}

/// Every check of a CUDA energy result at the cluster geometry.
void check_all(Session& s, const nddo_water::Result& r, const cpu::Frame& frame,
               std::string_view method, int waters) {
    nddo_water::check_energy_publication(r, frame);
    nddo_water::check_twin(s, r,
                           cpu_twin(method, nddo_water::water_cluster(waters)));
    nddo_water::check_neutral(s, r);
    if (waters == 1)
        check_pin_energy(s, r, method);
}

ATV_PERF_CASE(s, {"semiempirical.nddo-energy.cold",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "CUDA NDDO run() (energy, charges): fresh method per call",
                  {"am1", "rm1"},
                  0.03,
                  1e-5}) {
    require_fp64();
    nddo_water::require_single_thread(s);
    const int waters = s.size(16);
    auto frame = nddo_water::water_cluster(waters);
    const auto method = nddo_water::method_of(s.variant());
    ATV_CUDA_CHECK(cudaFree(nullptr));
    with_cuda_method(method, [&]<class M>() {
        auto fresh = [] {
            return std::make_unique<M>(0, 1, nddo_water::kMaxIter,
                                       nddo_water::kDensityTol,
                                       nddo_water::kEnergyTolEv);
        };
        s.warmup([&] { fresh()->run(frame); });
        std::vector<std::unique_ptr<M>> methods; // destruction is not timed
        methods.reserve(static_cast<std::size_t>(s.repeats()));
        s.measure(1, "call", [&] {
            methods.push_back(fresh());
            methods.back()->run(frame);
        });
        const auto result = methods.back()->last_result();
        double iterations = 0;
        for (const auto& m : methods)
            iterations += m->last_result().iterations;
        s.metric("scf_iterations", iterations, "count");
        check_all(s, result, frame, method, waters);
    });
}

ATV_PERF_CASE(s, {"semiempirical.nddo-energy.warm",
                  Backend::cuda,
                  Scope::steady_loop,
                  "CUDA NDDO run() (energy, charges): one reused method",
                  {"am1", "rm1"},
                  0.03,
                  1e-5}) {
    require_fp64();
    nddo_water::require_single_thread(s);
    const int waters = s.size(16);
    const BigInt calls = s.steps(20);
    auto frame = nddo_water::water_cluster(waters);
    const auto method = nddo_water::method_of(s.variant());
    with_cuda_method(method, [&]<class M>() {
        M m(0, 1, nddo_water::kMaxIter, nddo_water::kDensityTol,
            nddo_water::kEnergyTolEv);
        s.warmup([&] {
            for (int i = 0; i < nddo_water::kWarmCalls; ++i)
                m.run(frame);
        });
        double iterations = 0;
        s.measure(static_cast<double>(calls), "call", [&] {
            for (BigInt c = 0; c < calls; ++c)
                iterations += m.run(frame).iterations;
        });
        s.metric("scf_iterations", iterations, "count");
        check_all(s, m.last_result(), frame, method, waters);
    });
}

/// Selects the energy/charge boundary: the default Evaluate also requests
/// forces, whose cost belongs to semiempirical.nddo-forces.resident.
class EnergyIntent final : public cuda::Component {
  public:
    std::string name() const override { return "benchmark_energy_intent"; }
    void launch(const cuda::LaunchContext& ctx) override {
        ctx.runtime.exec.forces_requested = false;
        ctx.runtime.exec.stress_requested = false;
        ctx.runtime.exec.initializing_forces = false;
        ctx.runtime.exec.trial_evaluation = false;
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
                 BigInt steps) {
        try {
            setup_pass(frame);
            BigInt index = 0;
            s.warmup([&] {
                for (int i = 0; i < nddo_water::kWarmCalls; ++i)
                    step_once(index++);
            });
            const long long before = iterations.count();
            s.measure(static_cast<double>(steps), "step", [&] {
                for (BigInt k = 0; k < steps; ++k) {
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

ATV_PERF_CASE(s, {"semiempirical.nddo-energy.resident",
                  Backend::cuda,
                  Scope::steady_loop,
                  "CUDA NDDO energy in a resident Evaluate loop",
                  {"am1", "rm1"},
                  0.03,
                  1e-6}) {
    require_fp64();
    nddo_water::require_single_thread(s);
    const int waters = s.size(16);
    const BigInt steps = s.steps(20);
    const auto method = nddo_water::method_of(s.variant());
    auto frame = nddo_water::water_cluster(waters);
    with_cuda_method(method, [&]<class M>() {
        Iterations iterations;
        M m(0, 1, nddo_water::kMaxIter, nddo_water::kDensityTol,
            nddo_water::kEnergyTolEv);
        m.on(ATV::nddo::Phase::check).add_ref(iterations, 100);
        EnergyIntent intent;
        ResidentEvaluate outer;
        outer.set_units("metal"); // NDDO publishes eV
        outer.on(evaluate::Phase::prepare).add_ref(intent);
        outer.on(evaluate::Phase::evaluate).add_ref(m);
        outer.build();
        outer.measure(s, frame, iterations, steps);
        const auto result = m.last_result(); // downloaded after the samples
        m.shutdown();
        check_all(s, result, frame, method, waters);
    });
}

} // namespace
