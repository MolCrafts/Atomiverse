// 64 diamond Si, Gamma, PZ81, 15/60 Ry, 64³ FFT, 128 bands, mixing 0.4.
// atv_perf run --case pw.projected-bands-cpu --size 2 --threads 1 --warmup 0 --repeats 1
// Alternate with Quantum ESPRESSO 7.6 pw.x + projwfc.x (lsym=false, diag_basis=false),
// one thread, density tolerance 1e-6 and conv_thr 1e-6 Ry respectively. After one warm-up,
// best of five on AMD EPYC 9655: Atomiverse 46.6711 s, reference 15.0858 s.
#include "atomiverse/cpu/planewave/projected_bands.h"
#include "si_supercell.h"
#include <numeric>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"pw.projected-bands-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Diamond silicon, Gamma PZ81 SCF and symmetric atomic projections",
                  {"si"}})
{
    const int side = pw_si::size_of(s);
    const auto frame = pw_si::make_si_supercell(side);
    auto si = std::make_shared<cpu::pw::UpfPseudopotential>(source_path("tests/data/pw/Si_lda_nc.upf"));
    cpu::pw::PW method{{si}, 15, cpu::xc::XCType::PZ81};
    const int points = 32 * side;
    method.set_grid({points, points, points});
    method.set_convergence(1e-6);
    method.set_mixing(0.4);
    method.set_max_iter(100);
    cpu::pw::ProjectedBandsResult result;
    auto sample = [&] { result = cpu::pw::ProjectedBands{}.compute(method, frame); };
    s.warmup(sample);
    s.measure(1, "call", sample);
    const double total = std::accumulate(result.populations.begin(), result.populations.end(), 0.0);
    const double charge = 4.0 * frame.nlocal();
    if (!result.scf_converged || !std::isfinite(result.energy_ha) || !(total > 0 && total <= charge + 1e-8))
        throw std::runtime_error("Invalid projected electron count or SCF energy");
    s.metric("energy_ha", result.energy_ha, "Ha");
    s.metric("projected_electrons", total, "electrons");
    const double occupied = std::accumulate(result.occupations.begin(), result.occupations.end(), 0.0);
    s.check_invariant("occupation", occupied - charge, 1e-8, "electrons", "Four valence electrons per silicon atom");
}
} // namespace
