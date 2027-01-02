/// @file benchmarks/perf/semiempirical/nddo_energy_cpu.cpp
/// @brief CPU NDDO energy-and-charge calls (method run(), no forces) on the
///        distorted water clusters of nddo_water.h (AM1, RM1; --size waters,
///        default 16; FP64, one thread).
///
/// semiempirical.nddo-energy-cold-cpu: each sample constructs a fresh method
/// and calls run(). semiempirical.nddo-energy-warm-cpu: one method,
/// kWarmCalls untimed calls per --warmup, then --steps calls per sample at
/// fixed or moving geometry (accepted density reused).
/// Checks: the monomer (--size 1) energy and charges against the OpenMOPAC
/// pins; cpu-warm against a fresh method (cold restart); every result's
/// Mulliken charges sum to zero (neutral closed shell). Clusters in
/// cpu-cold have no external number and keep only that invariant.
#include <memory>
#include <vector>

#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/cpu/semiempirical/mndo.h"
#include "atomiverse/cpu/semiempirical/pm3.h"
#include "atomiverse/cpu/semiempirical/rm1.h"
#include "nddo_water.h"

namespace
{
using namespace ATV;
using namespace atv_perf;
namespace se = ATV::cpu::semiempirical;

template <class F>
void with_cpu_method(std::string_view method, F&& f)
{
    nddo_water::with_method<se::AM1, se::RM1, se::MNDO, se::PM3>(method, f);
}

/// The monomer pins without the forces (an energy call publishes none).
void check_pin_energy(Session& s, const nddo_water::Result& r, std::string_view method)
{
    const auto& p = nddo_water::pin(method);
    const std::string source = "OpenMOPAC 23.2.5 " + std::string(method) + " distorted water";
    s.check_oracle("mopac_energy", r.total_energy_ev, p.energy_ev, 1e-6, 0.0, "eV", source);
    nddo_water::check_vector(s, "mopac_max_charge", true, r.mulliken_charges, p.charges, 1e-7, "e", source);
}

ATV_PERF_CASE(s, {"semiempirical.nddo-energy-cold-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "CPU NDDO run() (energy, charges): fresh method per call",
                  {"am1", "rm1"},
                  0.03,
                  1e-5})
{
    nddo_water::require_single_thread(s);
    const int waters = s.size(16);
    auto frame = nddo_water::water_cluster(waters);
    const auto method = nddo_water::method_of(s.variant());
    with_cpu_method(method, [&]<class M> {
        auto fresh = [] {
            auto m = std::make_unique<M>(0, 1);
            nddo_water::set_controls(*m);
            return m;
        };
        s.warmup([&] { fresh()->calc_energy(frame); });
        std::vector<std::unique_ptr<M>> methods; // destruction is not timed
        methods.reserve(static_cast<std::size_t>(s.repeats()));
        s.measure(1, "call", [&] {
            methods.push_back(fresh());
            methods.back()->calc_energy(frame);
        });
        const auto& r = methods.back()->last_result();
        double iterations = 0;
        for (const auto& m : methods)
            iterations += m->last_result().iterations;
        s.metric("scf_iterations", iterations, "count");
        nddo_water::check_neutral(s, r);
        if (waters == 1)
            check_pin_energy(s, r, method);
    });
}

ATV_PERF_CASE(s, {"semiempirical.nddo-energy-warm-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "CPU NDDO run() (energy, charges): one reused method",
                  {"am1", "rm1", "am1-moving", "rm1-moving", "mndo-moving", "pm3-moving"},
                  0.03,
                  1e-5})
{
    nddo_water::require_single_thread(s);
    const int waters = s.size(16);
    const BigInt calls = s.steps(20);
    auto frame = nddo_water::water_cluster(waters);
    const auto method = nddo_water::method_of(s.variant());
    with_cpu_method(method, [&]<class M> {
        M m(0, 1);
        nddo_water::set_controls(m);
        s.warmup([&] {
            for (int i = 0; i < nddo_water::kWarmCalls; ++i)
                m.calc_energy(frame);
        });
        const bool move = nddo_water::moving(s.variant());
        int step = 0;
        double iterations = 0;
        s.measure(static_cast<double>(calls), "call", [&] {
            for (BigInt c = 0; c < calls; ++c)
            {
                if (move)
                    nddo_water::moving_geometry(frame, ++step);
                iterations += m.calc_energy(frame).iterations;
            }
        });
        s.metric("scf_iterations", iterations, "count");
        const auto& r = m.last_result();
        nddo_water::check_neutral(s, r);
        if (waters == 1 && !move)
            check_pin_energy(s, r, method);
        auto at = nddo_water::water_cluster(waters);
        if (move)
            nddo_water::moving_geometry(at, step);
        M cold(0, 1);
        nddo_water::set_controls(cold);
        nddo_water::check_twin(s, r, cold.calc_energy(at), nddo_water::kColdRestartWhy);
    });
}

} // namespace
