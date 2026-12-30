/// @file Frozen Γ UKS Hubbard bands of a periodic chain of H3 doublets.
/// One sample includes build and Bands::compute from a fresh PBE method.
/// 18 H atoms, 12 points, 8 threads on AMD EPYC 9655, best of five alternating
/// rounds after warm-up. atv_perf run --case gpw.bands-cpu --threads 8
/// --warmup 0 --repeats 1 took 43.2165 s. Python build + Bands.compute took
/// 36.3323 s. CP2K 2026.2 cp2k.psmp ENERGY + BAND_STRUCTURE took 64.8672 s
/// with an explicit 1×1×1 Γ mesh and ATOMIC guess.
#include <array>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../core/perf.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/gpw/bands_dos.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::gpw;
using namespace atv_perf;

ATV_PERF_CASE(s, {"gpw.bands-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GPW net Mulliken DFT+U bands along Gamma-X",
                  {"plus-u-chain"},
                  0.03,
                  1e-3})
{
    constexpr int repeats = 6;
    constexpr int atoms = 3 * repeats;
    constexpr auto h = molrs::Element::H;
    constexpr double bohr = units::kBohrInAngstrom;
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
    Bands bands;
    bands.set_n_bands(atoms);
    std::vector<std::array<double, 3>> path;
    for (int i = 0; i <= 11; ++i)
        path.push_back({i / 22.0, 0., 0.});
    bands.set_path(std::move(path));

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
}
} // namespace
