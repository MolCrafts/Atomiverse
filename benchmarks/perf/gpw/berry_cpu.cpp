/// @file benchmarks/perf/gpw/berry_cpu.cpp
/// @brief Longitudinal polarization of 64 periodic hydrogen dimers.
/// Each site of a simple cubic lattice carries an inversion-symmetric
/// molecule. Inversion forces the total onto the half-quantum lattice.
/// Best of five warm alternations on AMD EPYC 9655, 128 H, 160 Ry,
/// OMP_NUM_THREADS=8 and OPENBLAS_NUM_THREADS=1 for both programs.
/// atv_perf run --case gpw.berry-cpu --repeats 1 --warmup 0 took 4.746 s.
/// CP2K 2026.2 cp2k.psmp -i pin.inp took 15.596 s (CP2K total, complex
/// 1x1x2 grid, occupied Wannier90 links, EPS_SCF 1e-8).
/// Polar water from test_berry_polarization.cpp on the same CPU and threads, PBE
/// 240 Ry, 1x1x2, EPS_SCF 1e-8. BerryPolarization.compute(method, frame)
/// and CP2K 2026.2 cp2k.psmp -i pin.inp (MOMENTS PERIODIC, doubled z)
/// took respectively 5.171 and 13.582 s for 3x3x2 (54 atoms), 13.219 and
/// 25.534 s for 4x3x3 (108 atoms), 23.327 and 33.639 s for 4x4x3 (144 atoms).

#include <cmath>

#include "../core/perf.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/gpw/berry_polarization.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"gpw.berry-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "PBE polarization of 64 hydrogen dimers on a two-point string",
                  {"longitudinal"},
                  0.03,
                  1e-5})
{
    constexpr double bohr = units::kBohrInAngstrom;
    constexpr int side = 4;
    constexpr double length = 7 * side * bohr;
    cpu::Frame frame(2 * side * side * side);
    frame.box = cpu::Box::orthorhombic(length, length, length);
    for (int atom = 0; atom < frame.nlocal(); ++atom)
    {
        const int site = atom / 2;
        const int plane = site / (side * side);
        const double sign = atom % 2 == 0 ? -1.0 : 1.0;
        frame.span(kAtom_atomic_number)[atom] = 1;
        frame.span(kAtom_x)[atom] = (3.5 + 7 * plane + sign * 0.55) * bohr;
        frame.span(kAtom_y)[atom] = (3.5 + 7 * (site / side % side) + sign * 0.25) * bohr;
        frame.span(kAtom_z)[atom] = (3.5 + 7 * (site % side) + sign * 0.20) * bohr;
    }
    constexpr auto h = molrs::Element::H;
    cpu::gpw::Kind kind{h, cpu::gpw::GaussianBasis(h, "DZV-GTH-PADE"), cpu::gpw::GthPotential(h, "GTH-PBE-q1")};
    cpu::gpw::GpwDft method{{kind}, 160.0, cpu::xc::XCType::PBE};
    method.set_grid(1, 40);
    method.set_convergence(1e-8, 1e-8);
    method.set_eps_default(1e-12);
    method.set_max_iter(200);
    method.build(frame);
    cpu::gpw::BerryPolarization berry;
    berry.set_strings(1, 2);
    berry.set_directions({false, false, true});
    cpu::gpw::BerryPolarizationResult result;
    auto call = [&] { result = berry.compute(method, frame); };
    s.warmup(call);
    s.measure(1, "call", call);
    s.metric("atoms", frame.nlocal(), "count");
    s.check_invariant("missing_direction", result.computed[2] ? 0 : 1, 0, "flag", "The z string must be evaluated.");
    s.check_oracle("polarization", std::remainder(result.p_frac[2], result.quantum), 0.0, 1e-5, 0.0, "e",
                   "CP2K 2026.2, complex SCF Wannier90 occupied links along z, 64 filled bands.");
}
} // namespace
