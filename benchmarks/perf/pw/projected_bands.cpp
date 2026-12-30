// atv_perf run --case pw.projected-bands-cpu --variant sic --size 2 --threads 1 --warmup 0 --repeats 1
// 64 atoms of 3C-SiC, Gamma, 128 bands, PBE (rounded PW92), 20/80 Ry, 64³ FFT, mixing 0.4.
// Density tolerance 1e-9, Quantum ESPRESSO 7.6 conv_thr=1e-9 Ry, diago_full_acc, nosym, noinv,
// lsym=false, diag_basis=false. One active thread each on AMD EPYC 9655. After one warm-up,
// five rounds (seconds) on a shared CPU with one-minute load 115–236 on 384 logical CPUs.
// Each round ran both executables, the two Python calls in alternating order, then the native call.
// pw.x + projwfc.x                                14.8283  35.5300  18.1012  17.1623  16.2831
// atv.pw.ProjectedBands().compute(method, frame)   6.7962   7.7974   7.0062   8.4678   8.1489
// Same Python call before the change (c5e19446a)  24.9473  32.1839  26.1413  30.8747  26.2412
// atv_perf (native call)                           6.6609   8.4398   6.4021   6.5596   7.8814
//
// Elemental baseline (--variant si) with 64 diamond Si, Gamma, PZ81, 15/60 Ry, 64³ FFT, 128 bands, mixing 0.4.
// atv_perf run --case pw.projected-bands-cpu --variant si --size 2 --threads 1 --warmup 0 --repeats 1
// Alternate with Quantum ESPRESSO 7.6 pw.x + projwfc.x (lsym=false, diag_basis=false),
// one thread, density tolerance 1e-6 and conv_thr 1e-6 Ry respectively. After one warm-up,
// best of five on AMD EPYC 9655 with load 132–181 on 384 logical CPUs, Atomiverse 12.3332 s, reference 14.7892 s.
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
