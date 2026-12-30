/// @file Restricted Gamma-point GAPW from a fresh density, 27 periodic waters.
/// 3 x 3 x 3 sites with 3.1 Angstrom spacing. PBE, DZVP-ALL/ALL, ORB,
/// FORCE_PAW, LMAXN0 2, GC_SIMPLE 160 x 302, four grids 600/60 Ry,
/// EPS_DEFAULT 1e-12, EPSFIT 1e-6, EPSISO 1e-12, EPSRHO0 1e-10,
/// EPS_SCF 1e-8, EPS_EIGVAL 1e-8, all states.
/// AMD EPYC 9655 96-Core Processor, eight threads, best of five after warm-up.
/// OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 for both.
/// Alternate atv_perf run --case gpw.gapw-rks-cpu --warmup 0
/// --repeats 1 (14.1144 s) with CP2K 2026.2 cp2k.psmp -i matched.inp
/// (73.6186 s), atomic guess, standard diagonalization, Broyden alpha 0.3.
#include "../core/perf.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/gapw_rks.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"gpw.gapw-rks-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Periodic all-electron restricted PBE energy of 27 waters",
                  {"energy"},
                  0.1,
                  1e-5})
{
    constexpr int side = 3;
    constexpr int atoms = 3 * side * side * side;
    constexpr double spacing = 3.1;
    cpu::Frame frame(atoms);
    frame.box = cpu::Box::cubic(side * spacing);
    constexpr double offsets[][3] = {{0, 0, 0}, {-0.02, 0.78, -0.58}, {-0.11, -0.74, -0.62}};
    for (int i = 0; i < atoms; ++i)
    {
        const int site = i / 3;
        const int plane = site / (side * side);
        const auto& d = offsets[i % 3];
        frame.span(kAtom_atomic_number)[i] = i % 3 == 0 ? 8 : 1;
        frame.span(kAtom_x)[i] = spacing * (plane + 0.5) + d[0];
        frame.span(kAtom_y)[i] = spacing * ((site / side) % side + 0.5) + d[1];
        frame.span(kAtom_z)[i] = spacing * (site % side + 0.5) + d[2];
    }
    cpu::gpw::GapwResult result;
    const auto solve = [&] {
        cpu::gpw::GapwRks method(600, 1e-8);
        method.build(frame);
        result = method.calc_energy(frame);
    };
    s.warmup(solve);
    s.measure(1, "call", solve);
    s.metric("atoms", atoms, "count");
    s.metric("scf_iterations", result.iterations, "count");
    s.check_oracle("energy", result.energy_ha, -2061.7203234839135, 1e-5, 0, "Ha",
                   "CP2K 2026.2 ENERGY| Total FORCE_EVAL, 27 waters as above, atomic guess, Broyden alpha 0.3");
}
} // namespace
