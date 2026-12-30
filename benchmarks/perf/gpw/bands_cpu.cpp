/// @file benchmarks/perf/gpw/bands_cpu.cpp
/// @brief Frozen GPW spectra with D3(BJ) or net Mulliken DFT+U along Gamma-X.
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
///
/// The plus-u-chain variant uses six H3 doublets.
/// One sample includes build and Bands::compute from a fresh PBE method.
/// 18 H atoms, 12 points, 8 threads on AMD EPYC 9655, best of five alternating
/// rounds after warm-up. atv_perf run --case gpw.bands-cpu --threads 8
/// --variant plus-u-chain --warmup 0 --repeats 1 took 43.2165 s. Python build
/// plus Bands.compute took 36.3323 s. CP2K 2026.2 cp2k.psmp took 64.8672 s
/// for ENERGY + BAND_STRUCTURE
/// with an explicit 1×1×1 Γ mesh and ATOMIC guess.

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
using namespace ATV::cpu::gpw;

ATV_PERF_CASE(s, {"gpw.bands-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Frozen GPW bands along Gamma-X",
                  {"gamma-x", "plus-u-chain"},
                  0.03,
                  1e-5})
{
    constexpr int intervals = 11;
    constexpr double bohr = units::kBohrInAngstrom;
    constexpr auto h = molrs::Element::H;
    Bands bands;
    std::vector<std::array<double, 3>> path;
    for (int i = 0; i <= intervals; ++i)
        path.push_back({0.5 * i / intervals, 0, 0});
    bands.set_path(std::move(path));

    if (s.variant() == "plus-u-chain")
    {
        constexpr int repeats = 6;
        constexpr int atoms = 3 * repeats;
        constexpr std::array x{3.0, 4.5, 10.0};
        cpu::Frame frame(atoms);
        frame.box = cpu::Box::orthorhombic(16 * repeats * bohr, 16 * bohr, 16 * bohr);
        for (int i = 0; i < atoms; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = 1;
            const int cell = i / 3;
            frame.span(kAtom_x)[i] = bohr * (16 * cell + x[i % 3]);
            frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 8 * bohr;
        }
        const GaussianBasis basis(h, "SZV-GTH-PADE",
                                  {{1,
                                    0,
                                    0,
                                    {8.3744350009, 1.8058681460, 0.4852531032, 0.1658235797},
                                    {1},
                                    1,
                                    {-0.0238943732, -0.1397943259, -0.2530970874, -0.6955307423}}});
        const Kind hydrogen(h, basis, GthPotential(h, "GTH-PBE-q1"));
        bands.set_n_bands(atoms);
        BandsResult result;
        const auto solve = [&] {
            GpwDft method({hydrogen}, 400, cpu::xc::XCType::PBE);
            method.set_grid(1, 40);
            method.set_local_pp_on_grid(false);
            method.set_eps_default(1e-12);
            method.set_convergence(1e-10, 1e-10);
            method.set_max_iter(200);
            method.set_spin(2 * repeats, repeats);
            method.set_plus_u({PlusU{h, 0, 0.035 * units::kHartreeInEv, PlusUProjector::NetMulliken}});
            method.build(frame);
            result = bands.compute(method, frame);
            if (!result.scf_converged || !(result.gap_ha > 0))
                throw std::runtime_error("Expected a converged insulating chain");
        };
        s.warmup(solve);
        s.measure(1, "call", solve);
        s.metric("atoms", atoms, "count");
        s.metric("gap", result.gap_ha, "Ha");
        s.check_oracle("indirect_gap", result.gap_ha, 0.40587866490806707, 2e-5, 0., "Ha",
                       "CP2K 2026.2 UKS, MULLIKEN U-J 0.035 Ha, analytic GTH, PBE, one 400 Ry grid, "
                       "EPS_SCF 1e-10, all bands at 12 points on Gamma-X");
        return;
    }

    constexpr int side = 4;
    constexpr int atoms = 2 * side * side * side;
    constexpr int levels = 2 * atoms;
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
    Kind kind{h, GaussianBasis(h, "DZV-GTH-PADE"), GthPotential(h, "GTH-PBE-q1")};
    GpwDft method{{kind}, 320.0, cpu::xc::XCType::PBE};
    method.set_convergence(1e-11, 1e-11);
    method.set_eps_default(1e-12);
    method.set_max_iter(200);
    method.set_grid(1);
    method.set_local_pp_on_grid(false);
    method.set_dispersion(gpw::D3{pw::D3Damping::bj});
    method.build(frame);
    bands.set_n_bands(levels);

    BandsResult result;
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
