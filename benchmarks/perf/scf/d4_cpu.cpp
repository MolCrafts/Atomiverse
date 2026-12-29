#include "atomiverse/cpu/scf/dftd4.h"
#include "water_chain.h"

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"scf.d4-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Isolated PBE-D4 energy and forces on a water chain",
                  {"pair", "atm"},
                  0.03,
                  1e-4})
{
    const int waters = s.size(16);
    if (waters < 1)
        throw UsageError("--size must be positive");
    const auto frame = water_chain::make(waters);
    ATV::cpu::scf::D4 method;
    method.set_three_body(s.variant() == "atm" ? 1.0 : 0.0);
    double energy = 0.0;
    std::vector<std::array<double, 3>> forces;
    auto evaluate = [&] {
        energy = method.calc_energy(frame);
        forces = method.calc_forces(frame);
    };
    s.warmup(evaluate);
    s.measure(1, "call", evaluate);
    if (!std::isfinite(energy) || forces.size() != static_cast<std::size_t>(frame.nlocal()))
        throw std::runtime_error("Invalid D4 result");
    for (const auto& f : forces)
    {
        for (double component : f)
        {
            if (!std::isfinite(component))
                throw std::runtime_error("Nonfinite D4 force");
        }
    }
    s.metric("atoms", frame.nlocal(), "count");
}
} // namespace
