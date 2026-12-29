/// @file benchmarks/perf/gpw/vv10_cpu.cpp
/// @brief One self-consistent periodic PBE + original VV10 energy from the atomic guess.
/// atv_perf run --case gpw.vv10-cpu --threads 16 --warmup 1 --repeats 3
/// CP2K 2026.2 offers only revised VV10 for nonlocal dispersion. PySCF 2.15.1
/// supplies fixed-density checks in the unit tests, not a matched GPW call.
#include <cmath>
#include <stdexcept>

#include "../core/perf.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/xc/xc_functional.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"gpw.vv10-cpu", Backend::cpu, Scope::warm_e2e, "GPW PBE + original VV10, periodic water", {"energy"}})
{
    constexpr int side = 3;
    constexpr int atoms = 3 * side * side * side;
    constexpr double spacing = 3.15; // Å
    constexpr double edge = side * spacing;
    cpu::Frame cell(atoms);
    cell.box = cpu::Box::orthorhombic(edge, edge, edge);
    for (int i = 0; i < atoms; ++i)
    {
        const int site = i / 3;
        const int atom = i % 3;
        cell.span(kAtom_atomic_number)[i] = atom == 0 ? 8 : 1;
        cell.span(kAtom_x)[i] = spacing * (site / (side * side) + 0.5) + (atom == 0   ? 0.
                                                                          : atom == 1 ? 0.7586
                                                                                      : -0.7586);
        cell.span(kAtom_y)[i] = spacing * (site / side % side + 0.5);
        cell.span(kAtom_z)[i] = spacing * (site % side + 0.5) + (atom == 0 ? 0. : 0.5043);
    }
    using namespace cpu::gpw;
    using molrs::Element;
    GpwDft method{{{Element::O, GaussianBasis(Element::O, "DZVP-MOLOPT-GTH"), GthPotential(Element::O, "GTH-PBE-q6")},
                   {Element::H, GaussianBasis(Element::H, "DZVP-MOLOPT-GTH"), GthPotential(Element::H, "GTH-PBE-q1")}},
                  150.,
                  cpu::xc::XCType::PBE};
    method.set_grid(1);
    method.set_convergence(1e-7);
    method.set_dispersion(ATV::gpw::NonlocalCorrelation::vv10);
    method.build(cell);
    const auto call = [&] {
        auto frame = cell;
        method.calc_energy(frame);
    };
    s.warmup(call);
    s.measure(1, "call", call);
    const auto& result = method.last_result();
    if (!result.converged || !result.vv10_shape || !std::isfinite(result.energy_ha) || result.e_disp == 0.)
        throw std::runtime_error("GPW VV10 requires a converged energy and nonlocal grid");
    const double total = result.e_kinetic + result.e_loc_sr + result.e_es + result.e_xc + result.e_disp;
    s.check_invariant("total_energy", std::abs(total - result.energy_ha), 1e-10, "Ha",
                      "The final energy includes the published nonlocal term once");
    s.metric("atoms", atoms, "count");
    s.metric("scf_iterations", result.iterations, "count");
    s.metric("energy", result.energy_ha, "Ha");
    s.metric("dispersion", result.e_disp, "Ha");
}
} // namespace
