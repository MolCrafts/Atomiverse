/// @file benchmarks/perf/gpw/berry_cpu.cpp
/// @brief Longitudinal polarization of eight periodic hydrogen dimers.
/// Each site of a simple cubic lattice carries an inversion-symmetric
/// molecule. Inversion forces the total onto the half-quantum lattice.
/// atv_perf run --case gpw.berry-cpu --threads 8, 16 atoms, 160 Ry.
/// Initial single-call trial on AMD EPYC 9655, eight threads, from Python
/// 1.653 s, CP2K 2026.2 cp2k.psmp -i pin.inp 3.382 s (full complex
/// 1x1x2 SCF, Wannier90 export). These are exploratory wall times.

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
                  "PBE polarization of eight hydrogen dimers on a two-point string",
                  {"longitudinal"},
                  0.03,
                  1e-5})
{
    constexpr double bohr = units::kBohrInAngstrom;
    cpu::Frame frame(16);
    frame.box = cpu::Box::orthorhombic(14 * bohr, 14 * bohr, 14 * bohr);
    for (int atom = 0; atom < frame.nlocal(); ++atom)
    {
        const int site = atom / 2;
        const int plane = site / 4;
        const double sign = atom % 2 == 0 ? -1.0 : 1.0;
        frame.span(kAtom_atomic_number)[atom] = 1;
        frame.span(kAtom_x)[atom] = (3.5 + 7 * plane + sign * 0.55) * bohr;
        frame.span(kAtom_y)[atom] = (3.5 + 7 * (site / 2 % 2) + sign * 0.25) * bohr;
        frame.span(kAtom_z)[atom] = (3.5 + 7 * (site % 2) + sign * 0.20) * bohr;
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
    s.check_oracle("polarization", std::remainder(result.p_frac[2], result.quantum), 0.0, 1e-5, 0.0, "e",
                   "CP2K 2026.2, complex SCF Wannier90 occupied links along z, eight filled bands.");
}
} // namespace
