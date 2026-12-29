/// @file benchmarks/perf/gpw/vv10_cpu.cpp
/// @brief One self-consistent periodic PBE + original VV10 energy from the atomic guess.
/// OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 atv_perf run --case gpw.vv10-cpu --warmup 1 --repeats 3
/// AMD EPYC 9655, 16 OpenMP threads, one BLAS thread, best of five warm calls.
/// Python method.calc_energy(frame), same 48 waters and 150 Ry as below, took 45.779 s.
/// CP2K 2026.2 and Quantum ESPRESSO 7.6 offer revised VV10 only for this dispersion term.
/// For the first density of 3×2×2 waters at 25 Ry (30×20×20), Vv10::evaluate with potential
/// took 0.008605 s per call in batches of 40. PySCF 2.15.1 _vv10nlc with spectral derivatives
/// and 17³ inner images took 47.298 s on that grid. No matched GPW timing is available.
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
    constexpr int nx = 4;
    constexpr int ny = 4;
    constexpr int nz = 3;
    constexpr int atoms = 3 * nx * ny * nz;
    constexpr double spacing = 3.15; // Å
    constexpr double dx[] = {0., 0.7586, -0.7586};
    cpu::Frame cell(atoms);
    cell.box = cpu::Box::orthorhombic(nx * spacing, ny * spacing, nz * spacing);
    for (int i = 0; i < atoms; ++i)
    {
        const int site = i / 3;
        const int atom = i % 3;
        cell.span(kAtom_atomic_number)[i] = atom == 0 ? 8 : 1;
        const int plane = site / (ny * nz);
        cell.span(kAtom_x)[i] = spacing * (plane + 0.5) + dx[atom];
        cell.span(kAtom_y)[i] = spacing * (site / nz % ny + 0.5);
        cell.span(kAtom_z)[i] = spacing * (site % nz + 0.5) + (atom == 0 ? 0. : 0.5043);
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
