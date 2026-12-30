/// @file benchmarks/perf/gpw/g0w0_cpu.cpp
/// @brief One spectral G0W0 call after a converged fixed-occupation PBE reference.
///
/// AMD EPYC 9655, one active thread each, best of five alternating samples after warm-up.
/// Timed GpwDft.g0w0 and PySCF 2.15.1 GDF.build + KRGWAC.kernel on converged PBE
/// orbitals, including screening and exchange integrals. Both used the full mesh,
/// periodic exchange, all bands and the grids and fitting parameters below.
///
/// silicon: 8 Si, two tetragonal diamond cells along z (lattice constant 5.43 Å),
/// 32 SZV-GTH bands per point on a 2 × 1 × 1 mesh. Python 13.2965 s, PySCF 67.6009 s.
/// atv_perf run --case gpw.g0w0-cpu --variant silicon --threads 1 --warmup 0 --repeats 1
/// took 13.0265 s. The gap check uses the band edges. Away from the gap, Padé
/// continuation can select a different root from the strongest spectral pole.
///
/// periodic: 24 H in twelve dimers spaced 6 Bohr apart on a 3 × 2 × 2 lattice,
/// 24 bands at each of three k points. Python 43.9649 s, PySCF 19.5083 s.

#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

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
                  "Periodic spectral G0W0 after PBE",
                  {"periodic", "silicon"},
                  0.03,
                  0.01})
{
    const bool silicon = s.variant() == "silicon";
    cpu::Frame frame(silicon ? 8 : 24);
    std::vector<Kind> kinds;
    if (silicon)
    {
        constexpr double a = 5.43;
        constexpr double edge = a / std::numbers::sqrt2;
        constexpr double sites[4][3] = {{0, 0, 0}, {0.5, 0.5, 0.5}, {0.5, 0, 0.25}, {0, 0.5, 0.75}};
        frame.box = cpu::Box::orthorhombic(edge, edge, 2 * a);
        for (int atom = 0; atom < 8; ++atom)
        {
            const auto& site = sites[atom % 4];
            frame.span(kAtom_atomic_number)[atom] = 14;
            frame.span(kAtom_x)[atom] = site[0] * edge;
            frame.span(kAtom_y)[atom] = site[1] * edge;
            const int layer = atom / 4;
            frame.span(kAtom_z)[atom] = (site[2] + layer) * a;
        }
        constexpr auto si = molrs::Element::Si;
        const GaussianBasis basis(si, "SZV-GTH",
                                  {{3,
                                    0,
                                    1,
                                    {1.20324036, 0.468838597, 0.167985391, 0.057561689},
                                    {1, 1},
                                    2,
                                    {0.3290356759, 0.0474536439, -0.2533162616, -0.2594495462, -0.7870936517,
                                     -0.5440932235, -0.1909870193, -0.3623984652}}});
        kinds.emplace_back(si, basis, GthPotential(si, "GTH-PBE-q4"));
    }
    else
    {
        constexpr double bohr = units::kBohrInAngstrom;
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
        kinds.emplace_back(h, basis, GthPotential(h, "GTH-PBE-q1"));
    }
    GpwDft method(std::move(kinds), 140, cpu::xc::XCType::PBE);
    method.set_eps_default(1e-11);
    method.set_convergence(1e-11, 1e-10);
    method.set_max_iter(200);
    if (silicon)
    {
        method.set_k_points(ATV::electronic::KPointList{{{-0.25, 0, 0}, {0.25, 0, 0}}, {1, 1}});
    }
    else
    {
        method.set_k_points(ATV::electronic::KPointList{{{0, 0, 0}, {0, 1.0 / 3, 0}, {0, -1.0 / 3, 0}}, {1, 1, 1}});
    }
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
    if (silicon)
    {
        s.check_oracle("indirect gap", result->indirect_gap_ev, 5.005757466314, 0.01, 0.0, "eV",
                       "PySCF 2.15.1 KRKS/KRGWAC, 27x27x80 grid, exxdiv=None, fc=False, "
                       "GDF s,p,d at 0.11, 0.33, 1.0 and f at 0.33, 96 frequencies and 16 Pade points");
    }
    else
    {
        s.check_oracle("indirect gap", result->indirect_gap_ev, 20.954978344161, 0.01, 0.0, "eV",
                       "PySCF 2.15.1 KRKS/KRGWAC, 72x45x45 grid, exxdiv=None, fc=False, "
                       "GDF s,p at 0.32 and 0.64, 96 frequencies and 16 Pade points");
    }
}
} // namespace
