// atv_perf run --case pw.projected-bands-cpu --variant sic --size 2 --threads 1 --warmup 0 --repeats 1
// 64 atoms of 3C-SiC, Gamma, 128 bands, PBE (rounded PW92), 20/80 Ry, 64³ FFT, mixing 0.4.
// Density tolerance 1e-9, Quantum ESPRESSO 7.6 conv_thr=1e-9 Ry, diago_full_acc, nosym, noinv,
// lsym=false, diag_basis=false. One active thread each on AMD EPYC 9655. After one warm-up,
// five rounds (seconds) on a shared CPU with one-minute load 127–251 on 384 logical CPUs.
// Each round ran both executables, the two Python calls in alternating order, then the native call.
// pw.x + projwfc.x                                18.0337  18.6527  17.1474  19.0360  16.5953
// atv.pw.ProjectedBands().compute(method, frame)    44.8741  29.5950  36.1229  44.0241  29.9975
// Same Python call before the change (e873a27cf)  49.7800  58.8301  47.7140  57.0637  47.1333
// atv_perf (native call)                          34.0371  35.3205  26.9912  27.0354  26.7412
//
// Elemental baseline (--variant si): 64 diamond Si, Gamma, PZ81, 15/60 Ry, 64³ FFT, 128 bands, mixing 0.4.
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
                  "Diamond Si or zinc blende SiC, Gamma SCF and symmetric atomic projections",
                  {"si", "sic"}})
{
    const int side = pw_si::size_of(s);
    const bool sic = s.variant() == "sic";
    auto frame = pw_si::make_si_supercell(side);
    std::vector<std::shared_ptr<const electronic::NormConservingPotential>> potentials;
    potentials.push_back(std::make_shared<cpu::pw::UpfPseudopotential>(
        source_path(sic ? "tests/data/pw/Si_no_f.upf" : "tests/data/pw/Si_lda_nc.upf")));
    if (sic)
    {
        // The second FCC sublattice occupies rows 4–7 of each conventional cube.
        constexpr double lattice = 4.36; // Å
        frame.box.set_cell(Mat3::cubic(lattice * side));
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            frame.span(kAtom_x)[i] *= lattice / pw_si::kA;
            frame.span(kAtom_y)[i] *= lattice / pw_si::kA;
            frame.span(kAtom_z)[i] *= lattice / pw_si::kA;
            if (i % 8 >= 4)
            {
                frame.span(kAtom_atomic_number)[i] = 6;
                frame.span(kAtom_mass)[i] = 12.011;
            }
        }
        // HGH carbon with 2s and 2p orbitals, CP2K 2026.2 tests/QS/regtest-kind.
        potentials.push_back(std::make_shared<cpu::pw::UpfPseudopotential>(source_path("tests/data/pw/C.pbe-hgh.UPF")));
    }
    cpu::pw::PW method{
        std::move(potentials), sic ? 20.0 : 15.0, sic ? cpu::xc::XCType::PBE : cpu::xc::XCType::PZ81, {}, sic};
    const int points = 32 * side;
    method.set_grid({points, points, points});
    method.set_convergence(sic ? 1e-9 : 1e-6);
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
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("orbitals", result.atom_indices.size(), "count");
    s.metric("energy_ha", result.energy_ha, "Ha");
    s.metric("projected_electrons", total, "electrons");
    const double occupied = std::accumulate(result.occupations.begin(), result.occupations.end(), 0.0);
    s.check_invariant("occupation", occupied - charge, 1e-8, "electrons", "Four valence electrons per atom");
}
} // namespace
