/// @file benchmarks/perf/gpw/periodic_wannier_cpu.cpp
/// @brief Full-mesh SCF and Wannier localization of 18 inequivalent H₂ molecules.
///
/// AMD EPYC 9655, 36 atoms, 18 occupied bands, full 2×2×2 mesh, 108³ density grid.
/// One rank and one thread including BLAS, best of five alternating runs after warm-up.
/// Fresh Python GpwDft.build + PeriodicWannier.compute 22.2837 s,
/// atv_perf run --case gpw.mlwf-cpu --threads 1 --warmup 0 --repeats 1 took 23.6234 s.
/// CP2K 2026.2 cp2k.psmp -i pin.inp (atomic guess, k-space KS and S matrices),
/// PySCF 2.15.1 ft_aopair_kpts and Wannier90 3.1.0 wannier90.x ref took 55.1433 s including I/O.

#include "../core/perf.h"
#include "atomiverse/cpu/gpw/periodic_wannier.h"

#include <array>
#include <cmath>
#include <utility>

namespace
{
using namespace ATV;
using namespace ATV::cpu::gpw;
using namespace atv_perf;

ATV_PERF_CASE(s, {"gpw.mlwf-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Occupied GPW Wannier functions on a full 2x2x2 mesh",
                  {"pbe"},
                  0.03,
                  1e-3})
{
    constexpr int bands = 18;
    PeriodicWannierResult result;
    auto solve = [&] {
        constexpr auto h = molrs::Element::H;
        GpwDft method({Kind(h, GaussianBasis(h, "DZV-GTH-PADE"), GthPotential(h, "GTH-PBE-q1"))}, 400,
                      cpu::xc::XCType::PBE);
        method.set_grid(1, 40);
        method.set_local_pp_on_grid(false);
        method.set_eps_default(1e-12);
        method.set_convergence(1e-10, 1e-10);
        method.set_max_iter(200);
        cpu::Frame frame(2 * bands);
        frame.box = cpu::Box::orthorhombic(8.4, 8.4, 8.4);
        cpu::electronic::GaussianProjection trials;
        for (int i = 0; i < bands; ++i)
        {
            const int ix = i / 6;
            const std::array center{2.8 * (ix + 0.5), 2.8 * (i / 2 % 3 + 0.5), 4.2 * (i % 2 + 0.5)};
            trials.centers.push_back(center);
            for (int sign : {-1, 1})
            {
                const int j = 2 * i + (sign + 1) / 2;
                frame.span(kAtom_atomic_number)[j] = 1;
                frame.span(kAtom_x)[j] = center[0] + sign * (0.34 + 0.016 * std::sin(i + 1));
                frame.span(kAtom_y)[j] = center[1] + sign * (0.12 + 0.02 * std::sin(2 * i + 2));
                frame.span(kAtom_z)[j] = center[2] + sign * (0.09 + 0.03 * std::cos(i + 1));
            }
        }
        method.build(frame);
        PeriodicWannier w;
        w.set_projection(std::move(trials));
        w.set_convergence(1e-9);
        w.set_max_iter(1000);
        result = w.compute(method, frame);
    };
    s.warmup(solve);
    s.measure(1, "call", solve);
    s.metric("atoms", 2 * bands, "count");
    s.metric("bands", result.n_wann, "count");
    s.check_invariant("converged", result.converged ? 0 : 1, 0, "flag", "Every occupied band localized");
    s.check_oracle("total_spread", result.total_spread, 12.954874871, 1e-4, 0, "A^2",
                   "CP2K 2026.2 PBE, 400 Ry, analytic CORE_PPL, EPS_SCF 1e-10, full 2x2x2 mesh, KS/S CSR, "
                   "PySCF 2.15.1 Fourier overlaps, Wannier90 3.1.0 Omega Total at conv_tol=1e-12");
}
} // namespace
