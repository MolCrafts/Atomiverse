// Public Check observer for the three geometries shared by all twelve pins.
#include "nddo_mopac_fixtures.h"
#include <limits>
#include <stdexcept>
#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/semiempirical/am1_solver.cuh"
#include "atomiverse/cuda/semiempirical/mndo_solver.cuh"
#include "atomiverse/cuda/semiempirical/pm3_solver.cuh"
#include "atomiverse/cuda/semiempirical/rm1_solver.cuh"
namespace backend = ATV::cuda;
#else
#include "atomiverse/cpu/semiempirical/am1_solver.h"
#include "atomiverse/cpu/semiempirical/mndo_solver.h"
#include "atomiverse/cpu/semiempirical/pm3_solver.h"
#include "atomiverse/cpu/semiempirical/rm1_solver.h"
namespace backend = ATV::cpu;
#endif

namespace {
class Trace final : public backend::Component {
  public:
    int count = 0, first = 0;
    double previous = std::numeric_limits<double>::infinity();
    std::string name() const override { return "nddo_trace"; }
    void launch(const backend::LaunchContext& ctx) override {
        const auto& m = *ctx.runtime.loop.metrics;
        ++count;
        if (!std::isfinite(m.energy) || !std::isfinite(m.residual)
            || m.residual < 0
            || m.energy_change != std::abs(m.energy - previous))
            throw std::runtime_error("invalid Check metrics");
        previous = m.energy;
        if (!first && m.residual <= 1e-10 && m.energy_change <= 1e-12)
            first = count;
        std::printf("check %d %.17g %.17g %.17g\n", count, m.residual,
                    m.energy_change, m.energy);
    }
};

#ifdef ATV_HAS_CUDA
using ATV::Verdict;
__global__ void vote(const ATV::ConvergenceMetrics* values, ATV::BigInt step,
                     const int* enabled, Verdict* out, bool required) {
    if (*enabled)
        *out = !required || !isfinite(values->energy) ? Verdict::Stop
               : step >= 4                            ? Verdict::Converged
                                                      : Verdict::Continue;
}

class IterationPolicy final : public backend::Criterion {
    bool required_, device_;

  public:
    IterationPolicy(bool required, bool device)
        : required_(required), device_(device) {}
    std::string name() const override { return required_ ? "fifth" : "guard"; }
    bool contributes_to_convergence() const override { return required_; }
    DevicePolicy device_policy() const override {
        if (!device_)
            return {};
        return [required = required_](const ATV::ConvergenceMetrics* values,
                                      ATV::BigInt step, const int* enabled,
                                      Verdict* out, void* stream) {
            vote<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
                values, step, enabled, out, required);
        };
    }
    Verdict verdict(const backend::LoopState& state) override {
        if (device_)
            throw std::runtime_error("device policy was ignored");
        return !required_             ? Verdict::Stop
               : state.iteration >= 4 ? Verdict::Converged
                                      : Verdict::Continue;
    }
};

__global__ void inject_fault(backend::ForceFault* fault) {
    backend::raise_force_fault(fault, backend::ForceFault::kNddoForce, -1);
}

class RejectForce final : public backend::Component {
  public:
    std::string name() const override { return "reject_force"; }
    void launch(const backend::LaunchContext& ctx) override {
        inject_fault<<<1, 1, 0,
                       static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            ctx.frame.force_fault);
    }
};

template <class Method>
void check_policies(const char* name) {
    {
        auto frame =
            atv_reg_nddo_mopac::make_frame(atv_reg_nddo_mopac::kMndoPins[2]);
        Method method;
        method.forces(frame);
        RejectForce fault;
        backend::Evaluate parent;
        parent.set_units("metal");
        parent.on(ATV::evaluate::Phase::evaluate).add_ref(method);
        parent.on(ATV::evaluate::Phase::evaluate).add_ref(fault, 100);
        parent.build();
        try {
            parent.run(frame);
            throw std::logic_error("accepted a failed force");
        } catch (const std::runtime_error&) {
            const auto& result = method.last_result();
            if (method.converged() || result.converged || !method.has_density()
                || !result.forces_ev_a.empty())
                throw;
        }
    }
    for (bool nested : {false, true}) {
        auto frame =
            atv_reg_nddo_mopac::make_frame(atv_reg_nddo_mopac::kMndoPins[2]);
        Trace trace;
        IterationPolicy stop(false, true);
        Method method{0, 1, 8, 1.e4, 1.e4};
        method.on(ATV::nddo::Phase::check).add_ref(trace, 100);
        method.add_criterion_ref(stop);
        method.build();
        backend::Evaluate parent;
        parent.set_units("metal");
        if (nested) {
            parent.on(ATV::evaluate::Phase::evaluate).add_ref(method);
            parent.build();
        }
        try {
            if (nested)
                parent.run(frame);
            else
                method.forces(frame);
            throw std::logic_error("Check stop was discarded");
        } catch (const std::runtime_error&) {
            const auto& result = method.last_result();
            if (trace.count != 1 || method.converged() || result.converged
                || result.iterations != 1 || method.has_density()
                || !result.forces_ev_a.empty()
                || method.stop_reason() != stop.name())
                throw;
        }
    }
    for (bool device : {true, false}) {
        for (bool required : {false, true}) {
            auto frame = atv_reg_nddo_mopac::make_frame(
                atv_reg_nddo_mopac::kMndoPins[2]);
            IterationPolicy policy(required, device);
            // Both SCF thresholds pass on the second iteration.
            Method method{0, 1, 8, 1.e4, 1.e4};
            method.add_criterion_ref(policy);
            backend::Evaluate parent;
            parent.set_units("metal");
            parent.on(ATV::evaluate::Phase::evaluate).add_ref(method);
            parent.build();
            parent.enable_profiling(ATV::ProfileLevel::components);
            try {
                parent.run(frame);
                if (!device)
                    throw std::logic_error("accepted a host-only criterion");
                if (!required || !method.converged()
                    || method.last_result().iterations != 5)
                    throw std::runtime_error("incorrect combined convergence");
                const auto& profile = parent.profile();
                std::uint64_t cycles = 0;
                for (ATV::SiteId i = 0; i < profile.size(); ++i)
                    if (profile.key(i).component == "nested_driver")
                        cycles += profile.metrics(i)[static_cast<std::size_t>(
                            ATV::Metric::iterations)];
                if (cycles != 5)
                    throw std::logic_error("missing nested iterations");
            } catch (const std::invalid_argument& error) {
                if (device
                    || std::string(error.what()).find("device_policy()")
                           == std::string::npos
                    || method.has_density())
                    throw;
                std::printf("%s rejected host-only criterion required=%d\n",
                            name, required);
                continue;
            } catch (const std::runtime_error&) {
                if (!device || required || method.converged()
                    || method.stop_reason() != "guard"
                    || method.last_result().iterations != 1
                    || method.has_density())
                    throw;
            }
            std::printf("%s device_policy=%d required=%d iterations=%d\n", name,
                        device, required, method.last_result().iterations);
        }
    }
}
#endif

template <class Method>
void replay(const char* name) {
#ifdef ATV_HAS_CUDA
    check_policies<Method>(name);
#endif
    for (const auto& geometry : atv_reg_nddo_mopac::kMndoPins) {
        auto frame = atv_reg_nddo_mopac::make_frame(geometry);
        Trace trace;
        Method method;
        method.max_iter = 1000;
        method.density_tol = 1e-10;
        method.energy_tol = 1e-12;
        method.on(ATV::nddo::Phase::check).add_ref(trace, 100);
        static_cast<backend::Driver<ATV::nddo::Phase>&>(method).build();
        method.forces(frame);
        const auto& result = method.last_result();
        std::printf("%s atoms=%d first=%d observed=%d reported=%d\n", name,
                    geometry.count, trace.first, trace.count,
                    result.iterations);
        if (!result.converged || !trace.first
            || trace.first != result.iterations || trace.count != trace.first)
            throw std::runtime_error("incorrect first stop");
    }
}
} // namespace
int main() {
    replay<backend::semiempirical::AM1>("AM1");
    replay<backend::semiempirical::RM1>("RM1");
    replay<backend::semiempirical::MNDO>("MNDO");
    replay<backend::semiempirical::PM3>("PM3");
}
