/// @file benchmarks/perf/semiempirical/nddo_forces.cu
/// @brief CUDA complete NDDO force calls on distorted water clusters
///        (AM1, RM1, MNDO, PM3; --size = waters, default 16), each checked
///        against the same-settings CPU result (and, for the monomer, the
///        OpenMOPAC pins).
///
/// semiempirical.nddo-forces-cold-cuda (warm_e2e): each sample constructs a fresh
/// CUDA method and calls forces(): device solve plus host publication of E,
/// q and F. CUDA context start-up is outside every sample.
/// semiempirical.nddo-forces-resident-cuda (steady_loop): a benchmark-only
/// Evaluate author component keeps the method mounted on one device Frame;
/// a sample is --steps complete mounted steps. In moving mode a device
/// component writes the prescribed geometry inside the step. E, q and F are
/// downloaded and checked only after the samples.
///
/// Requires FP64 storage, work and CUDA precision (CMake gates the file).
#include <memory>
#include <vector>

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/cpu/semiempirical/mndo.h"
#include "atomiverse/cpu/semiempirical/pm3.h"
#include "atomiverse/cpu/semiempirical/rm1.h"
#include "atomiverse/cuda/semiempirical/am1.cuh"
#include "atomiverse/cuda/semiempirical/mndo.cuh"
#include "atomiverse/cuda/semiempirical/pm3.cuh"
#include "atomiverse/cuda/semiempirical/rm1.cuh"
#include "nddo_resident.cuh"

static_assert(sizeof(ATV::StorageReal) == sizeof(double) && sizeof(ATV::WorkReal) == sizeof(double),
              "the NDDO perf cases need ATV_REAL_STORAGE=ATV_REAL_WORK=double");

namespace
{
using namespace ATV;
using namespace atv_perf;
using namespace atv_perf::nddo_resident;

template <class F>
void with_cuda_method(std::string_view method, F&& f)
{
    nddo_water::with_method<cuda::semiempirical::AM1, cuda::semiempirical::RM1, cuda::semiempirical::MNDO,
                            cuda::semiempirical::PM3>(method, f);
}

/// The same-settings CPU result at @p frame's geometry (untimed).
nddo_water::Result cpu_twin(std::string_view method, cpu::Frame frame)
{
    nddo_water::Result out;
    nddo_water::with_method<cpu::semiempirical::AM1, cpu::semiempirical::RM1, cpu::semiempirical::MNDO,
                            cpu::semiempirical::PM3>(method, [&]<class M> {
        M m(0, 1);
        nddo_water::set_controls(m);
        out = m.calc_forces(frame);
    });
    return out;
}

void require_fp64()
{
    if (cuda::kPrecisionMode != cuda::PrecisionMode::Double)
        throw UsageError("the NDDO perf cases need ATV_CUDA_PREC_MODE=double");
}

ATV_PERF_CASE(s, {"semiempirical.nddo-forces-cold-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "CUDA NDDO forces(): fresh method per call, water clusters",
                  {"am1", "rm1", "mndo", "pm3"},
                  0.03,
                  1e-5})
{
    require_fp64();
    nddo_water::require_single_thread(s);
    const int waters = s.size(16);
    auto frame = nddo_water::water_cluster(waters);
    const auto method = nddo_water::method_of(s.variant());
    const auto twin = cpu_twin(method, frame);
    with_cuda_method(method, [&]<class M> {
        auto fresh = [] {
            auto m = std::make_unique<M>(0, 1);
            nddo_water::set_controls(*m);
            return m;
        };
        s.warmup([&] { fresh()->calc_forces(frame); });
        s.metric("device_free_before_bytes", free_device_bytes(), "bytes");
        std::vector<std::unique_ptr<M>> methods; // destruction is not timed
        methods.reserve(static_cast<std::size_t>(s.repeats()));
        s.measure(1, "call", [&] {
            methods.push_back(fresh());
            methods.back()->calc_forces(frame);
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

ATV_PERF_CASE(s, {"semiempirical.nddo-forces-resident-cuda",
                  Backend::cuda,
                  Scope::steady_loop,
                  "CUDA NDDO in a resident Evaluate loop, fixed or moving geometry",
                  {"am1-fixed", "am1-moving", "rm1-fixed", "rm1-moving", "mndo-fixed", "mndo-moving", "pm3-fixed",
                   "pm3-moving"},
                  0.03,
                  1e-6})
{
    require_fp64();
    nddo_water::require_single_thread(s);
    const int waters = s.size(16);
    const BigInt steps = s.steps(20);
    const bool move = nddo_water::moving(s.variant());
    const auto method = nddo_water::method_of(s.variant());
    auto frame = nddo_water::water_cluster(waters);
    s.metric("device_free_before_bytes", free_device_bytes(), "bytes");
    with_cuda_method(method, [&]<class M> {
        MovingGeometry geometry;
        M m(0, 1);
        nddo_water::set_controls(m);
        ResidentEvaluate outer(waters);
        if (move)
            outer.on(evaluate::Phase::prepare).add_ref(geometry);
        outer.on(evaluate::Phase::evaluate).add_ref(m);
        outer.build();
        outer.measure(s, frame, geometry, steps);
        const auto result = m.last_result(); // downloaded after the samples
        // The SCF loop is one device graph: only its last count is on the host.
        s.metric("last_step_scf_iterations", result.iterations, "count");
        m.shutdown();
        s.metric("device_free_after_bytes", free_device_bytes(), "bytes");
        nddo_water::check_publication(result, frame);
        auto at = nddo_water::water_cluster(waters);
        if (move)
            nddo_water::moving_geometry(at, geometry.step());
        check_resident(s, result, cpu_twin(method, at));
        if (waters == 1 && !move)
            nddo_water::check_pin(s, result, method);
    });
}

} // namespace
