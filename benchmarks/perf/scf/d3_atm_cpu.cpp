#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/scf/d3_zero.h"
#include "atomiverse/cpu/scf/dftd3.h"
#include "water_chain.h"
#include <numeric>

namespace
{
using namespace atv_perf;
using namespace ATV;

// atv_perf run --case scf.d3-atm-cpu --variant bj --size 10 --threads 1 --warmup 1 --repeats 1
// Best of five alternating energy and force calls on 1000 waters (3000 atoms, 3.1 Å spacing).
// AMD EPYC 9655, one thread each, Atomiverse and simple-dftd3 1.7.0 respectively.
// --variant bj took 19.245 s and 97.444 s. --variant zero took 19.931 s and 100.457 s.
ATV_PERF_CASE(s, {"scf.d3-atm-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Isolated PBE-D3 energy and forces with ATM on a cube of waters, --size waters per side",
                  {"bj", "zero"},
                  0.03,
                  1e-5})
{
    const int side = s.size(8);
    if (side < 1 || side > 894)
        throw UsageError("--size must give a positive water cube fitting int atom indices");
    constexpr double spacing = 3.1; // Å, one water per 29.791 Å³ (1.004 g/cm³)
    const int waters = side * side * side;
    auto frame = water_chain::make(waters);
    frame.box = cpu::Box::cubic(160 + 8 * side);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int w = i / 3;
        const int layer = w / side / side;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_x)[i] = (40 + spacing * (w % side)) * units::kAngstromInBohr;
        frame.span(kAtom_y)[i] = (40 + spacing * (w / side % side) + frame.span(kAtom_y)[i]) * units::kAngstromInBohr;
        frame.span(kAtom_z)[i] = (40 + spacing * layer + frame.span(kAtom_z)[i]) * units::kAngstromInBohr;
    }
    cpu::Evaluate driver;
    driver.set_units("electron");
    driver.set_neighbor(cpu::NeighborList<>{60, 0.3});
    if (s.variant() == "bj")
    {
        driver.set_evaluator(cpu::scf::D3BJ{1, .7875, .4289, 4.4407, 40, 60, 1});
    }
    else
    {
        driver.set_evaluator(cpu::scf::D3Zero{1, .722, 1.217, 1, 40, 60, 1});
    }
    driver.build();
    auto run = [&] { driver.run(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    auto sum = [&](auto key) {
        const auto col = frame.span(key);
        return std::accumulate(col.data(), col.data() + frame.nlocal(), 0.0);
    };
    s.check_invariant("net_force", std::hypot(sum(kAtom_fx), sum(kAtom_fy), sum(kAtom_fz)), 1e-9, "Ha/Bohr",
                      "Translation invariance of isolated dispersion");
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("energy", frame.meta.get(kEnergy), "Ha");
}
} // namespace
