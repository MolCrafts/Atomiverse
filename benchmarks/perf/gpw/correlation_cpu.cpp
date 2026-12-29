/// @file benchmarks/perf/gpw/correlation_cpu.cpp
/// @brief One direct RPA call after a converged periodic PBE calculation.
///
/// A dimer at each site of a 2 x 2 x 2 simple cubic lattice, spacing 7 Bohr.
/// The SCF and correlation use the same single 320 Ry grid. All 8 occupied
/// and 24 virtual orbitals enter the response at the Gamma point.

#include <stdexcept>

#include "../core/perf.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/xc/xc_functional.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"gpw.rpa-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Periodic direct RPA correlation of eight hydrogen dimers after PBE",
                  {"gamma"},
                  0.03,
                  1e-5})
{
    constexpr double bohr = units::kBohrInAngstrom;
    cpu::Frame frame(16);
    frame.box = cpu::Box::orthorhombic(14 * bohr, 14 * bohr, 14 * bohr);
    for (int site = 0; site < 8; ++site)
    {
        for (int end = 0; end < 2; ++end)
        {
            const int atom = 2 * site + end;
            const double sign = end == 0 ? -1.0 : 1.0;
            const int plane = site / 4;
            frame.span(kAtom_atomic_number)[atom] = 1;
            frame.span(kAtom_x)[atom] = (3.5 + 7 * plane + sign * 0.55) * bohr;
            frame.span(kAtom_y)[atom] = (3.5 + 7 * (site / 2 % 2) + sign * 0.25) * bohr;
            frame.span(kAtom_z)[atom] = (3.5 + 7 * (site % 2) + sign * 0.20) * bohr;
        }
    }
    constexpr auto hydrogen = molrs::Element::H;
    cpu::gpw::Kind kind{hydrogen, cpu::gpw::GaussianBasis(hydrogen, "DZV-GTH-PADE"),
                        cpu::gpw::GthPotential(hydrogen, "GTH-PBE-q1")};
    cpu::gpw::GpwDft method{{kind}, 320.0, cpu::xc::XCType::PBE};
    method.set_convergence(1e-11, 1e-11);
    method.set_eps_default(1e-10);
    method.set_max_iter(200);
    method.build(frame);
    if (!method.calc_energy(frame).converged)
        throw std::runtime_error("The PBE reference did not converge");

    const cpu::gpw::RpaResult* result = nullptr;
    auto call = [&] { result = &method.direct_rpa(); };
    s.warmup(call);
    s.measure(1, "call", call);
    if (result->n_occ != 8 || result->n_virt != 24 || !result->ri)
        throw std::runtime_error("Expected the full occupied and virtual spaces");
    s.metric("atoms", frame.nlocal(), "count");
    s.check_oracle("correlation", result->e_corr, -0.31475759278954, 1e-5, 0.0, "Ha",
                   "CP2K 2026.2 rev 9e9476c, RI-RPA energy, RI_63 Coulomb metric, 32 Clenshaw-Curtis points");
}
} // namespace
