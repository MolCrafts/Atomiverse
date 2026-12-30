/// @file benchmarks/perf/gpw/g0w0_cpu.cpp
/// @brief One spectral G0W0 call after a converged fixed-occupation PBE reference.
///
/// Twelve hydrogen dimers spaced 6 Bohr apart on a 3 × 2 × 2 lattice.
/// All 24 bands at each of three k points, including GW factor construction.
/// AMD EPYC 9655, one thread each, best of five alternating calls after warm-up.
/// atv_perf run --case gpw.g0w0-cpu --threads 1 --warmup 0 --repeats 1 took 38.0245 s.
/// Python GpwDft.g0w0 took 35.6759 s and PySCF 2.15.1 GDF.build + KRGWAC.kernel
/// took 17.6130 s with the grid and fitting parameters given below.

#include <stdexcept>

#include "../core/perf.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/xc/xc_functional.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::gpw;
using namespace atv_perf;

ATV_PERF_CASE(s, {"gpw.g0w0-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Spectral G0W0 of twelve hydrogen dimers after PBE",
                  {"periodic"},
                  0.03,
                  0.01})
{
    constexpr double bohr = units::kBohrInAngstrom;
    cpu::Frame frame(24);
    frame.box = cpu::Box::orthorhombic(18 * bohr, 12 * bohr, 12 * bohr);
    for (int atom = 0; atom < 24; ++atom)
    {
        const int site = atom / 2;
        const int plane = site / 4;
        frame.span(kAtom_atomic_number)[atom] = 1;
        frame.span(kAtom_x)[atom] = (6 * plane + (atom % 2 == 0 ? 2.3 : 3.7)) * bohr;
        frame.span(kAtom_y)[atom] = (6 * (site / 2 % 2) + 3) * bohr;
        frame.span(kAtom_z)[atom] = (6 * (site % 2) + 3) * bohr;
    }
    constexpr auto h = molrs::Element::H;
    const GaussianBasis basis(h, "H-s", {{1, 0, 0, {0.32}, {1}, 1, {1.0}}});
    GpwDft method({Kind(h, basis, GthPotential(h, "GTH-PBE-q1"))}, 140, cpu::xc::XCType::PBE);
    method.set_eps_default(1e-11);
    method.set_convergence(1e-11, 1e-10);
    method.set_max_iter(200);
    method.set_k_points(ATV::electronic::KPointList{{{0, 0, 0}, {0, 1.0 / 3, 0}, {0, -1.0 / 3, 0}}, {1, 1, 1}});
    method.build(frame);
    if (!method.calc_energy(frame).converged)
        throw std::runtime_error("The PBE reference did not converge");

    const G0W0Result* result = nullptr;
    auto call = [&] {
        result = &method.g0w0({}, true, G0W0Exchange::periodic);
        if (!result->converged)
            throw std::runtime_error("Unsolved quasiparticle equation");
    };
    s.warmup(call);
    s.measure(1, "call", call);
    s.metric("atoms", frame.nlocal(), "count");
    s.check_oracle("indirect gap", result->indirect_gap_ev, 20.954978344161, 0.01, 0.0, "eV",
                   "PySCF 2.15.1 KRKS/KRGWAC, 72x45x45 grid, exxdiv=None, fc=False, "
                   "GDF s,p at 0.32 and 0.64, 96 frequencies and 16 Pade points");
}
} // namespace
