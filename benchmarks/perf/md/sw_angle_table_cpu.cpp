#include "sw_liquid.h"
#include <numbers>

namespace
{
using namespace ATV;
using namespace atv_perf;

// 50,653 periodic Si atoms at 0.055/A^3, cutoff 3.77118 A, skin 0.3 A.
// atv_perf run --case md.sw-angle-table-cpu --threads 1 --warmup 1 --repeats 1
// Best of five alternating trials on one AMD EPYC 9655 thread, list rebuilt each call.
// Native 0.251818 s, Python Evaluate.run 0.211490 s, LAMMPS 22 Jul 2025 update 4
// sw/angle/table (run 0 pre yes post no) 0.273102 s.
ATV_PERF_CASE(s, {"md.sw-angle-table-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Silicon with tabulated angular energy and torque",
                  {"periodic"}})
{
    cpu::SWPotential p{molrs::Element::Si, "stillinger-weber"};
    std::vector<double> degrees;
    std::vector<double> energies;
    std::vector<double> torques;
    constexpr double rad = std::numbers::pi / 180;
    for (int t = 0; t <= 180; ++t)
    {
        const double delta = std::cos(t * rad) - p.cos_theta0();
        degrees.push_back(t);
        energies.push_back(p.lambda_eps() * delta * delta);
        torques.push_back(2 * p.lambda_eps() * delta * std::sin(t * rad) * rad);
    }
    cpu::StillingerWeber::AngleTables tables;
    tables[{"Si", "Si", "Si"}] = {degrees, energies, torques, 2048, "spline", std::nullopt};
    time_sw_liquid(s, cpu::StillingerWeber{p, true, tables});
}
} // namespace
