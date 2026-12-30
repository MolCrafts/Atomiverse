/// @file benchmarks/perf/gpw/mp2_cpu.cpp
/// @brief One full-mesh RI-GPW MP2 call on converged periodic PBE orbitals.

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

ATV_PERF_CASE(s, {"gpw.mp2-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Periodic MP2 correlation of six hydrogen dimers after PBE",
                  {"full-mesh"},
                  0.03,
                  1e-5})
{
    // A 3 x 2 x 1 array with 5 Bohr spacing and one dimer per site.
    constexpr double bohr = units::kBohrInAngstrom;
    cpu::Frame frame(12);
    frame.box = cpu::Box::orthorhombic(15 * bohr, 10 * bohr, 5 * bohr);
    for (int atom = 0; atom < 12; ++atom)
    {
        const int site = atom / 2;
        const int column = site / 2;
        const double sign = atom % 2 == 0 ? -1.0 : 1.0;
        frame.span(kAtom_atomic_number)[atom] = 1;
        frame.span(kAtom_x)[atom] = (2.5 + 5 * column + sign * 0.55) * bohr;
        frame.span(kAtom_y)[atom] = (2.5 + 5 * (site % 2) + sign * 0.25) * bohr;
        frame.span(kAtom_z)[atom] = (2.5 + sign * 0.20) * bohr;
    }

    constexpr auto h = molrs::Element::H;
    cpu::gpw::Kind kind{h, cpu::gpw::GaussianBasis(h, "DZV-GTH-PADE"), cpu::gpw::GthPotential(h, "GTH-PBE-q1")};
    cpu::gpw::GpwDft method{{kind}, 320.0, cpu::xc::XCType::PBE};
    method.set_k_points(electronic::KPointList{{{0, 0, 0}, {1.0 / 3, 0, 0}, {-1.0 / 3, 0, 0}}, {1, 1, 1}});
    method.set_convergence(1e-10, 1e-10);
    method.set_eps_default(1e-11);
    method.set_max_iter(200);
    method.build(frame);
    if (!method.calc_energy(frame).converged)
        throw std::runtime_error("The PBE reference did not converge");

    const cpu::gpw::Mp2Result* result = nullptr;
    auto call = [&] { result = &method.mp2(); };
    s.warmup(call);
    s.measure(1, "call", call);
    if (result->n_occ != 6 || result->n_virt != 18 || result->n_kpts != 3 || !result->ri)
        throw std::runtime_error("Expected the full orbital space at all three k points");
    s.metric("atoms", frame.nlocal(), "count");
    constexpr auto reference = "PySCF 2.15.1, KRKS PBE, KMP2.kernel, FFTDF 90x60x30, exxdiv=None, no frozen orbitals";
    s.check_oracle("opposite spin", result->e_corr_os, -0.1853989487341262, 1e-5, 0.0, "Ha", reference);
    s.check_oracle("same spin", result->e_corr_ss, -0.007365675731994786, 1e-5, 0.0, "Ha", reference);
}
} // namespace
