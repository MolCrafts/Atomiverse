/// @file benchmarks/perf/semiempirical/nddo_forces_cpu.cpp
/// @brief CPU complete NDDO force calls on distorted water clusters
///        (AM1, RM1, MNDO, PM3; --size = waters, default 16).
///
/// semiempirical.nddo-forces.cpu-cold: each sample constructs a fresh method
/// and calls forces() (process and libraries warm, method cold).
/// semiempirical.nddo-forces.cpu-warm: one method, `kWarmCalls` untimed calls
/// per --warmup, then --steps calls per sample, at a fixed geometry or along
/// the prescribed moving sequence (electronic guess reused; not BOMD).
/// Checks: the monomer (--size 1, fixed geometry) against the OpenMOPAC
/// pins. cpu-warm (every size, fixed or moving): the reused method's last
/// result against a fresh method at the final geometry (cold restart).
/// cpu-cold: no external number exists for clusters (OpenMOPAC has none
/// pinned), so every size also carries the invariants |sum F| = 0 and the
/// largest force component against a central difference of the energy.
#include <memory>
#include <vector>

#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/cpu/semiempirical/mndo.h"
#include "atomiverse/cpu/semiempirical/pm3.h"
#include "atomiverse/cpu/semiempirical/rm1.h"
#include "nddo_water.h"

namespace {
using namespace ATV;
using namespace atv_perf;
namespace se = ATV::cpu::semiempirical;

template <class F>
void with_cpu_method(std::string_view method, F&& f) {
    nddo_water::with_method<se::AM1, se::RM1, se::MNDO, se::PM3>(method, f);
}

ATV_PERF_CASE(s, {"semiempirical.nddo-forces.cpu-cold",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "CPU NDDO forces(): fresh method per call, water clusters",
                  {"am1", "rm1", "mndo", "pm3"},
                  0.03,
                  1e-5}) {
    nddo_water::require_single_thread(s);
    const int waters = s.size(16);
    auto frame = nddo_water::water_cluster(waters);
    const auto method = nddo_water::method_of(s.variant());
    with_cpu_method(method, [&]<class M>() {
        auto fresh = [] {
            return std::make_unique<M>(0, 1, nddo_water::kMaxIter,
                                       nddo_water::kDensityTol,
                                       nddo_water::kEnergyTolEv);
        };
        s.warmup([&] { fresh()->calc_forces(frame); });
        // Methods are kept until after the samples: destruction is not timed.
        std::vector<std::unique_ptr<M>> methods;
        methods.reserve(static_cast<std::size_t>(s.repeats()));
        s.measure(1, "call", [&] {
            methods.push_back(fresh());
            methods.back()->calc_forces(frame);
        });
        nddo_water::check_publication(methods.back()->last_result(), frame);
        double iterations = 0;
        for (const auto& m : methods)
            iterations += m->last_result().iterations;
        s.metric("scf_iterations", iterations, "count");
        if (waters == 1)
            nddo_water::check_pin(s, methods.back()->last_result(), method);
        nddo_water::check_force_invariants(
            s, methods.back()->last_result(), frame, [&](cpu::Frame f) {
                return fresh()->calc_energy(f).total_energy_ev;
            });
    });
}

ATV_PERF_CASE(s,
              {"semiempirical.nddo-forces.cpu-warm",
               Backend::cpu,
               Scope::steady_loop,
               "CPU NDDO forces(): one reused method, fixed or moving geometry",
               {"am1-fixed", "am1-moving", "rm1-fixed", "rm1-moving",
                "mndo-fixed", "mndo-moving", "pm3-fixed", "pm3-moving"},
               0.03,
               1e-5}) {
    nddo_water::require_single_thread(s);
    const int waters = s.size(16);
    const BigInt calls = s.steps(20);
    auto frame = nddo_water::water_cluster(waters);
    const bool move = nddo_water::moving(s.variant());
    const auto method = nddo_water::method_of(s.variant());
    with_cpu_method(method, [&]<class M>() {
        M m(0, 1, nddo_water::kMaxIter, nddo_water::kDensityTol,
            nddo_water::kEnergyTolEv);
        s.warmup([&] {
            for (int i = 0; i < nddo_water::kWarmCalls; ++i)
                m.calc_forces(frame);
        });
        int step = 0;
        double iterations = 0;
        s.measure(static_cast<double>(calls), "call", [&] {
            for (BigInt c = 0; c < calls; ++c) {
                if (move)
                    nddo_water::moving_geometry(frame, ++step);
                iterations += m.calc_forces(frame).iterations;
            }
        });
        nddo_water::check_publication(m.last_result(), frame);
        s.metric("scf_iterations", iterations, "count");
        if (waters == 1 && !move)
            nddo_water::check_pin(s, m.last_result(), method);
        auto at = nddo_water::water_cluster(waters);
        if (move)
            nddo_water::moving_geometry(at, step);
        M cold(0, 1, nddo_water::kMaxIter, nddo_water::kDensityTol,
               nddo_water::kEnergyTolEv);
        nddo_water::check_twin(s, m.last_result(), cold.calc_forces(at),
                               nddo_water::kColdRestartWhy);
    });
}

} // namespace
