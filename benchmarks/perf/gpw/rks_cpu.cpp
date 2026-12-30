/// @file benchmarks/perf/gpw/rks_cpu.cpp
/// @brief Periodic PBE energy and forces from a fresh core guess.
///
/// 72 H atoms, AMD EPYC 9655 96-Core Processor, one rank, OMP_NUM_THREADS=8,
/// OPENBLAS_NUM_THREADS=1 and MKL_NUM_THREADS=1. After warm-up, alternate
/// atv_perf run --case gpw.rks-cpu --threads 8 --warmup 0 --repeats 1 and cp2k.psmp -i matched.inp.
/// Best of five including setup, Atomiverse 14.3893 s and CP2K 2026.2 74.452 s (total timer).
///
/// Same processor and BLAS settings, two OpenMP threads, 12 displaced waters (36 atoms, 96 orbitals),
/// 2 × 2 × 3 cells of side 5.85 Bohr, explicit kinds, same PBE grid and thresholds as below.
/// Alternate Python GpwDft.build and calc_forces on a fresh frame with cp2k.psmp -i matched.inp.
/// Best of five after warm-up, Atomiverse 7.35165 s and CP2K 2026.2 41.1762 s (38.735 s total timer).

#include <array>
#include <cmath>
#include <utility>

#include "../core/perf.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/gpw.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::gpw;
using namespace atv_perf;

ATV_PERF_CASE(s, {"gpw.rks-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Periodic PBE forces with explicit Gaussian contractions and GTH projectors",
                  {"explicit-forces"},
                  0.03,
                  1e-3})
{
    constexpr int nx = 3;
    constexpr int ny = 3;
    constexpr int nz = 4;
    constexpr int atoms = 2 * nx * ny * nz;
    constexpr double bohr = units::kBohrInAngstrom;
    double energy = 0;
    std::array<double, 3> force{};
    int iterations = 0;
    auto solve = [&] {
        constexpr auto h = molrs::Element::H;
        GaussianBasis basis(h, "trial",
                            {{1,
                              0,
                              0,
                              {8.3744350009, 1.8058681460, 0.4852531032, 0.1658235797},
                              {2},
                              2,
                              {-0.0238943732, 0, -0.185, 0, -0.2530970874, 0, -0.6955307423, 1}}});
        GthPotential potential(h, "trial", 1, 0.2, {-4.17890044, 0.72446331},
                               {{0, 0.35, 2, {0.20, -0.075, -0.075, 0.10}}});
        GpwDft method({Kind(h, std::move(basis), std::move(potential))}, 400, cpu::xc::XCType::PBE);
        method.set_grid(1, 40);
        method.set_local_pp_on_grid(false);
        method.set_eps_default(1e-12);
        method.set_convergence(1e-10, 1e-10);
        method.set_max_iter(200);
        cpu::Frame frame(atoms);
        frame.box = cpu::Box::orthorhombic(12 * nx * bohr, 11 * ny * bohr, 10 * nz * bohr);
        // Replicate the dimer at fixed density. Give each atom a different displacement in Bohr.
        for (int i = 0; i < atoms; ++i)
        {
            const int j = i / 2;
            const int ix = j / (ny * nz);
            frame.span(kAtom_atomic_number)[i] = 1;
            frame.span(kAtom_x)[i] = bohr * (12 * ix + (i % 2 != 0 ? 6.55 : 5.45) + 0.015 * std::sin(i + 1));
            frame.span(kAtom_y)[i] =
                bohr * (11 * (j / nz % ny) + (i % 2 != 0 ? 5.65 : 5.15) + 0.015 * std::sin(2 * (i + 1)));
            frame.span(kAtom_z)[i] =
                bohr * (10 * (j % nz) + (i % 2 != 0 ? 4.80 : 4.40) + 0.015 * std::sin(3 * (i + 1)));
        }
        method.build(frame);
        const auto& result = method.calc_forces(frame);
        energy = result.energy_ha;
        iterations = result.iterations;
        force = {frame.span(kAtom_fx)[0], frame.span(kAtom_fy)[0], frame.span(kAtom_fz)[0]};
    };
    s.warmup(solve);
    s.measure(1, "call", solve);
    s.metric("atoms", atoms, "count");
    s.metric("scf_iterations", iterations, "count");
    constexpr const char* source =
        "CP2K 2026.2 Quickstep ENERGY_FORCE, same periodic cell, inline basis and potential, "
        "GGA_X_PBE + GGA_C_PBE, CORE_PPL ANALYTIC, single 400 Ry grid, EPS_DEFAULT 1e-12, EPS_SCF 1e-10";
    s.check_oracle("energy", energy, -37.26886990632289, 3e-6, 0, "Ha", source);
    constexpr double reference[3] = {-0.13140507016357, -0.0566985367773539, -0.0469956488427166};
    for (int d = 0; d < 3; ++d)
    {
        s.check_oracle(std::array{"fx", "fy", "fz"}[d], force[d] * units::kEvPerAngstromInHartreePerBohr, reference[d],
                       1e-5, 0, "Ha/Bohr", source);
    }
}
} // namespace
