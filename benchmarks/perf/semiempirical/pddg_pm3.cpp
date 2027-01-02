/// @brief Fresh PDDG/PM3 single point with analytic forces on a water cluster.
#include "atomiverse/cpu/semiempirical/pddg_pm3.h"
#include "nddo_water.h"
#include <optional>

namespace
{
using namespace atv_perf;
using ATV::cpu::semiempirical::PDDGPM3;

ATV_PERF_CASE(s, {"semiempirical.pddg-pm3-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "PDDG/PM3 energy, charges and analytic forces on distorted waters",
                  {},
                  0.03,
                  1e-5})
{
    nddo_water::require_single_thread(s);
    auto frame = nddo_water::water_cluster(s.size(40));
    // tight_p_conv=1: the same limit on density and on energy in kcal/mol.
    const auto configure = [](PDDGPM3& method) {
        method.set_convergence(1e-10, 1e-10 / 23.061);
        method.set_max_iter(1000);
    };
    std::optional<PDDGPM3> method;
    const auto evaluate = [&] {
        configure(method.emplace());
        method->calc_forces(frame);
    };
    s.warmup(evaluate);
    s.measure(1, "call", evaluate);
    if (!method)
        throw std::logic_error("PDDG/PM3 benchmark requires a measured call");
    const auto& result = method->last_result();
    nddo_water::check_publication(result, frame);
    nddo_water::check_neutral(s, result);
    nddo_water::check_force_invariants(s, result, frame, [&](ATV::cpu::Frame& displaced) {
        PDDGPM3 point;
        configure(point);
        return point.calc_energy(displaced).total_energy_ev;
    });
    s.metric("energy", result.total_energy_ev, "eV");
    s.metric("formation", method->last_heat_of_formation(), "eV");
    s.metric("scf_iterations", result.iterations, "count");
}
} // namespace
