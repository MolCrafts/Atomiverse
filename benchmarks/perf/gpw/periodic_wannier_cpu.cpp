/// @file benchmarks/perf/gpw/periodic_wannier_cpu.cpp
/// @brief Full 2×2×2 GPW mesh and occupied-band localization in diamond silicon.
///
/// AMD EPYC 9655, one rank and one thread including BLAS, best of five alternating runs after warm-up.
/// 32 Si atoms, 64 occupied bands, PBE, four grids (400/60 Ry), SCF 1e-10, max |G| < 1e-9 Å².
/// atv_perf run --case gpw.mlwf-cpu --variant silicon --threads 1 --warmup 0 --repeats 1 took 60.5313 s.
/// Python GpwDft.build + PeriodicWannier.compute on a fresh frame took 58.6405 s.
/// CP2K 2026.2 cp2k.psmp -i pin.inp (atomic guess, Broyden mixing, k-space KS/S export),
/// PySCF 2.15.1 ft_aopair_kpts and Wannier90 3.1.0 wannier90.x ref took 43.1149 s including I/O.
/// The direct hydrogen overlap export lacked adjoint reverse links. Verify the final Si gradient from the checkpoint
/// (fixed_step 2, num_cg_steps 1, conv_window 370) since Wannier90 stops on the change of spread.
///
/// The hydrogen variant retains the spread check for 18 inequivalent H₂ molecules.

#include "../core/perf.h"
#include "atomiverse/cpu/gpw/periodic_wannier.h"

#include <array>
#include <cmath>
#include <numbers>
#include <utility>

namespace
{
using namespace ATV;
using namespace ATV::cpu::gpw;
using namespace atv_perf;

constexpr int repeats = 2;
constexpr int cells = repeats * repeats * repeats;

void silicon(cpu::Frame& frame, cpu::electronic::GaussianProjection& trials)
{
    constexpr double a = 5.43;
    constexpr double edge = a / std::numbers::sqrt2;
    constexpr double sites[4][3] = {{0, 0, 0}, {0.5, 0.5, 0.5}, {0.5, 0, 0.25}, {0, 0.5, 0.75}};
    const auto bonds = diamond_bct_bond_midpoints(a);
    frame.box = cpu::Box::orthorhombic(repeats * edge, repeats * edge, repeats * a);
    int atom = 0;
    for (int i = 0; i < cells; ++i)
    {
        const std::array tile{i / (repeats * repeats), i / repeats % repeats, i % repeats};
        const std::array origin{tile[0] * edge, tile[1] * edge, tile[2] * a};
        for (const auto& site : sites)
        {
            frame.span(kAtom_atomic_number)[atom] = 14;
            frame.span(kAtom_x)[atom] = origin[0] + site[0] * edge;
            frame.span(kAtom_y)[atom] = origin[1] + site[1] * edge;
            frame.span(kAtom_z)[atom] = origin[2] + site[2] * a;
            ++atom;
        }
        for (auto center : bonds)
        {
            for (int d = 0; d < 3; ++d)
                center[d] += origin[d];
            trials.centers.push_back(center);
        }
    }
}

void hydrogen(cpu::Frame& frame, cpu::electronic::GaussianProjection& trials)
{
    frame.box = cpu::Box::orthorhombic(8.4, 8.4, 8.4);
    for (int i = 0; i < 18; ++i)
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
}

ATV_PERF_CASE(s, {"gpw.mlwf-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Occupied GPW Wannier functions on a full 2x2x2 mesh",
                  {"silicon", "hydrogen"},
                  0.03,
                  1e-3})
{
    const bool si = s.variant() == "silicon";
    const int atoms = si ? 4 * cells : 36;
    PeriodicWannierResult result;
    auto solve = [&] {
        constexpr auto h = molrs::Element::H;
        constexpr auto z = molrs::Element::Si;
        // Si SZV-GTH-PADE, BASIS_SET, one 3s and one 3p contraction.
        const GaussianBasisSet shell{3,
                                     0,
                                     1,
                                     {1.2032422345, 0.4688409786, 0.1679863234, 0.0575619526},
                                     {1, 1},
                                     2,
                                     {0.3290350445, 0.0474539126, -0.2533118323, -0.2594473573, -0.7870946277,
                                      -0.5440929303, -0.1909898479, -0.3624010364}};
        GpwDft method({si ? Kind(z, GaussianBasis(z, "SZV-GTH-PADE", {shell}), GthPotential(z, "GTH-PBE-q4"))
                          : Kind(h, GaussianBasis(h, "DZV-GTH-PADE"), GthPotential(h, "GTH-PBE-q1"))},
                      400, cpu::xc::XCType::PBE);
        method.set_grid(si ? 4 : 1, si ? 60 : 40);
        method.set_local_pp_on_grid(false);
        method.set_eps_default(si ? 1e-16 : 1e-12);
        method.set_convergence(1e-10, 1e-10);
        method.set_max_iter(200);
        cpu::Frame frame(atoms);
        cpu::electronic::GaussianProjection trials;
        if (si)
        {
            silicon(frame, trials);
        }
        else
        {
            hydrogen(frame, trials);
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
    s.metric("atoms", atoms, "count");
    s.metric("bands", result.n_wann, "count");
    s.check_invariant("occupied", std::abs(result.n_wann - (si ? 2 * atoms : atoms / 2)), 0, "count",
                      "All occupied bands");
    s.check_invariant("converged", result.converged ? 0 : 1, 0, "flag", "Every occupied band localized");
    s.check_oracle("total_spread", result.total_spread, si ? 127.420929313 : 12.954874871, 1e-4, 0, "A^2",
                   "CP2K 2026.2 PBE, 400 Ry, analytic CORE_PPL, EPS_SCF 1e-10, full 2x2x2 mesh, KS/S CSR, "
                   "PySCF 2.15.1 Fourier overlaps, Wannier90 3.1.0 Omega Total at conv_tol=1e-12");
}
} // namespace
