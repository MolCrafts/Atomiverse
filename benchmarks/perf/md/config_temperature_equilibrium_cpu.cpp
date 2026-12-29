/// @brief Configurational temperature sampled during velocity Verlet in a Born liquid.
#include "../components/host.h"
#include "atomiverse/cpu/dynamics/configurational_temperature.h"
#include "atomiverse/cpu/dynamics/fix_csvr.h"
#include "atomiverse/cpu/potentials/pair_born.h"

namespace atv_perf
{
namespace
{
using namespace ATV;

ATV_PERF_CASE(s, {"md.config-temperature-equilibrium-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Born liquid with configurational temperature every ten Verlet steps",
                  {"born"}})
{
    const int side = s.size(36);
    if (side < 6 || side > 1290)
        throw UsageError("Born liquid needs a side in [6,1290]");
    auto initial = component::typed_liquid(side);
    constexpr double dt = component::kLiquid.dt;
    constexpr double r = 2.5;
    const std::vector<cpu::BornTypeCoeff> coeffs{{1, 1, 2 / (3 * std::pow(r, 6)), r / 6, r, 1, r * r / 4}};
    cpu::ConfigurationalTemperature observer{10};
    cpu::md::MD bath;
    cpu::md::MD md;
    for (auto* driver : {&bath, &md})
    {
        driver->set_units("lj");
        driver->set_integrator(cpu::md::VelocityVerlet{dt});
        driver->set_neighbor(cpu::NeighborList<>{r, 0.3});
        driver->set_evaluator(cpu::PairBorn{coeffs, r});
    }
    bath.set_thermostat(cpu::md::FixCSVR{1, 0.1, dt, 9147});
    bath.build();
    bath.run(initial, 500);
    md.set_observer_ref(observer);
    md.build();
    const BigInt steps = s.steps(100);
    cpu::Frame frame(initial);
    cpu::Frame restart(initial);
    Timer timer(s, md, frame, steps);
    timer.set_reset([&] {
        md.run(restart, 0);
        frame = initial;
        md.run(frame, 0);
    });
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("mean_force_sq", observer.mean().force_sq, "lj");
    s.metric("mean_laplacian", observer.mean().laplacian, "lj");
    s.metric("mean_temperature", observer.mean().temperature, "lj");
    s.check_invariant("samples", std::abs(static_cast<double>(observer.samples() - (steps + 9) / 10)), 0, "count",
                      "Sample the first step and every tenth step thereafter");
    s.check_invariant("ratio",
                      std::abs(observer.mean().temperature - observer.mean().force_sq / observer.mean().laplacian),
                      1e-12, "lj", "Temperature is the ratio of the two run means in reduced units");
}
} // namespace
} // namespace atv_perf
