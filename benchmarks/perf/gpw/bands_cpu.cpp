/// @file benchmarks/perf/gpw/bands_cpu.cpp
/// @brief Gamma SCF and the full frozen PBE-D3(BJ) spectrum along Gamma-X.
///
/// Hydrogen dimers on a cubic lattice of spacing 7 Bohr. One 320 Ry grid,
/// analytic local potential, DZV-GTH-PADE/GTH-PBE-q1. All occupied and
/// virtual levels at 12 points (11 intervals in reciprocal lattice units).
///
/// 128 H atoms, AMD EPYC 9655 96-Core Processor, one rank, eight OpenMP
/// threads, single-threaded BLAS. Alternate Python Bands.compute, cp2k.psmp
/// -i matched.inp and atv_perf run --case gpw.bands-cpu --threads 8
/// --warmup 0 --repeats 1. Best of five after one warm-up round, respectively
/// 6.07581 s, 29.7400 s (CP2K 2026.2) and 7.87813 s.

#include <array>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../core/perf.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/bands_dos.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"gpw.bands-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Frozen PBE-D3(BJ) bands of a periodic hydrogen crystal",
                  {"gamma-x"},
                  0.03,
                  1e-5})
{
    constexpr int side = 4;
    constexpr int atoms = 2 * side * side * side;
    constexpr int levels = 2 * atoms;
    constexpr int intervals = 11;
    constexpr double bohr = units::kBohrInAngstrom;
    cpu::Frame frame(atoms);
    frame.box = cpu::Box::cubic(7 * side * bohr);
    for (int i = 0; i < atoms; ++i)
    {
        const int site = i / 2;
        const int plane = site / (side * side);
        const double sign = i % 2 == 0 ? -1.0 : 1.0;
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = (3.5 + 7 * plane + sign * 0.55) * bohr;
        frame.span(kAtom_y)[i] = (3.5 + 7 * (site / side % side) + sign * 0.25) * bohr;
        frame.span(kAtom_z)[i] = (3.5 + 7 * (site % side) + sign * 0.20) * bohr;
    }
    constexpr auto h = molrs::Element::H;
    cpu::gpw::Kind kind{h, cpu::gpw::GaussianBasis(h, "DZV-GTH-PADE"), cpu::gpw::GthPotential(h, "GTH-PBE-q1")};
    cpu::gpw::GpwDft method{{kind}, 320.0, cpu::xc::XCType::PBE};
    method.set_convergence(1e-11, 1e-11);
    method.set_eps_default(1e-12);
    method.set_max_iter(200);
    method.set_grid(1);
    method.set_local_pp_on_grid(false);
    method.set_dispersion(gpw::D3{pw::D3Damping::bj});
    method.build(frame);
    cpu::gpw::Bands bands;
    std::vector<std::array<double, 3>> path;
    for (int i = 0; i <= intervals; ++i)
        path.push_back({0.5 * i / intervals, 0, 0});
    bands.set_path(std::move(path));
    bands.set_n_bands(levels);

    cpu::gpw::BandsResult result;
    auto solve = [&] { result = bands.compute(method, frame); };
    s.warmup(solve);
    s.measure(1, "call", solve);
    if (!result.scf_converged || result.eigenvalues_ha.size() != intervals + 1 ||
        result.eigenvalues_ha.back().size() != levels)
        throw std::runtime_error("Expected a converged SCF and the full Gamma-X path");
    s.metric("atoms", atoms, "count");
    constexpr auto source = "CP2K 2026.2, GGA_X_PBE + GGA_C_PBE, D3(BJ), EPS_DEFAULT 1e-12, EPS_SCF 1e-11, Gamma SCF, "
                            "ENERGY and BAND_STRUCTURE with NPOINTS 11";
    s.check_oracle("energy", result.energy_ha, -74.08219972329954, 1e-5, 0.0, "Ha", source);
    s.check_oracle("highest_x_from_lowest_gamma",
                   result.eigenvalues_ha.back().back() - result.eigenvalues_ha.front().front(), 1.7354792247591508,
                   1e-5, 0.0, "Ha", source);
}
} // namespace
