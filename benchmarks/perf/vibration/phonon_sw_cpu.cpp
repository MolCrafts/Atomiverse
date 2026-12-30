#include "../core/timer.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/sw.h"
#include "atomiverse/cpu/vibration/phonon.h"
#include "atomiverse/cpu/vibration/phonon_dispersion.h"

#include <array>
#include <utility>
#include <vector>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case 'vibration.phonon-sw*' --warmup 1 --repeats 5 --threads 1
// Python, AMD EPYC 9655, one thread, best of five after one warm-up, full SW Si, 216 atoms:
// Phonon(3,3,3).run(unit) 65.86 ms, path.compute(result, unit) 11.62 ms for 101 points.
// The reference is a closed form (Stillinger & Weber, Phys. Rev. B 31, 5262, 1985).
// At the radial minimum only the first two shells couple. Both fit within the
// 2x2x2 pin of python/tests/test_phonon_sw.py and this 3x3x3 supercell.
constexpr double kOptical = 594.8351859645279;
constexpr auto kSource = "Stillinger-Weber Si (1985), 28.085 u, central differences at 0.001 Angstrom";

void prepare(Session& s, cpu::Frame& unit, cpu::vib::Phonon& driver)
{
    constexpr double edge = 5.430949778405214;
    constexpr std::array<std::array<double, 3>, 4> fcc{{{0, 0, 0}, {0, .5, .5}, {.5, 0, .5}, {.5, .5, 0}}};
    unit.box = cpu::Box::cubic(edge);
    for (int i = 0; i < 8; ++i)
    {
        const auto& site = fcc[i % 4];
        const double shift = i < 4 ? .125 : .375;
        unit.span(kAtom_x)[i] = edge * (site[0] + shift);
        unit.span(kAtom_y)[i] = edge * (site[1] + shift);
        unit.span(kAtom_z)[i] = edge * (site[2] + shift);
        unit.span(kAtom_tag)[i] = i + 1;
        unit.span(kAtom_atomic_number)[i] = 14;
        unit.span(kAtom_mass)[i] = 28.085;
    }
    cpu::SWPotential potential{molrs::Element::Si, "stillinger-weber"};
    driver.set_neighbor(cpu::NeighborList<>{potential.cutoff(), 0.3, 1, 0, true});
    driver.set_evaluator(cpu::StillingerWeber{potential});
    driver.set_threads(s.threads());
    driver.build();
    s.metric("atoms", 216, "count");
}

ATV_PERF_CASE(s, {"vibration.phonon-sw-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Diamond Si finite displacements and supercell modes",
                  {"si216"}})
{
    cpu::Frame unit(8);
    cpu::vib::Phonon driver(3, 3, 3);
    prepare(s, unit, driver);
    Timer timer(s, driver, unit, 1);
    timer.warmup();
    timer.measure();
    const auto& result = driver.last_result();
    s.check_invariant("mode_count_error", static_cast<double>(result.frequencies.size()) - 648, 0, "count",
                      "Three modes per Si atom");
    s.check_oracle("highest_mode", result.frequencies.at(647), kOptical, 0, 1e-8, "cm^-1", kSource);
}

ATV_PERF_CASE(s, {"vibration.phonon-sw-path-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Diamond Si dispersion at 101 fractional wave vectors",
                  {"si216"}})
{
    cpu::Frame unit(8);
    cpu::vib::Phonon driver(3, 3, 3);
    prepare(s, unit, driver);
    const auto result = driver.run(unit);
    std::vector<std::array<double, 3>> points;
    for (int i = 0; i <= 50; ++i)
        points.push_back({i / 100., 0., 0.});
    for (int i = 1; i <= 50; ++i)
        points.push_back({.5, i / 100., i / 100.});
    cpu::vib::PhononDispersion path;
    path.set_qfrac(std::move(points));
    cpu::vib::PhononDispersionResult bands;
    auto compute = [&] { bands = path.compute(result.hessian, unit, result.na, result.nb, result.nc); };
    s.warmup(compute);
    s.measure(1, "path", compute);
    s.check_invariant("point_count_error", static_cast<double>(bands.frequencies_cm.size()) - 101, 0, "count",
                      "Two segments sharing an endpoint");
    s.check_invariant("branch_count_error", bands.n_branches - 24, 0, "count", "Three branches per basis site");
    s.check_oracle("gamma_optical", bands.frequencies_cm.at(0).at(23), kOptical, 0, 1e-8, "cm^-1", kSource);
    s.check_oracle("corner_optical", bands.frequencies_cm.at(100).at(23), 559.2865370407969, 0, 1e-8, "cm^-1", kSource);
}
} // namespace
