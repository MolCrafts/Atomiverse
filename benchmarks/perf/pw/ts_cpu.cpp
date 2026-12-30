#include "ts.h"
namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"pw.si-ts-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "CPU plane-wave PBE with TS on diamond silicon",
                  {"pbe-ts"},
                  0.03,
                  1e-3})
{
    pw_si::measure_ts<ATV::cpu::pw::PW>(s, "pw.si-ts-cpu");
}

// Generate Si_compact.upf with write_compact_si(Path("Si_compact.upf")) from python/tests/test_pw_ts_ensembles.py.
// OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=1 atv_perf run --case pw.si-ts-kpoints-cpu --variant tetragonal
//     --size 2 --warmup 0 --repeats 1. Alternate with Quantum ESPRESSO 7.6 (mpiexec -n 24 pw.x -ndiag 1,
// one thread per rank). Discard one pair. Best of five on AMD EPYC 9655 for 32 Si, 64 bands, 72x72x96 FFT:
// 48.7972 s for calc_energy and 53.4094 s for pw.x. One-minute load averages ranged from 140 to 227.
ATV_PERF_CASE(s, {"pw.si-ts-kpoints-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Fixed-occupation PBE with TS on a full 2x1x1 silicon mesh",
                  {"pbe-ts", "tetragonal"},
                  0.03,
                  1e-3})
{
    using namespace ATV;
    const int n = pw_si::size_of(s);
    const bool tetragonal = s.variant() == "tetragonal";
    auto frame = pw_si::make_si_supercell(n, tetragonal);
    frame.span(kAtom_x)[0] += 0.04;
    frame.span(kAtom_y)[0] += 0.02;
    // Match the compact free-atom profile used by the ensemble pins in the narrower cell.
    const auto upf = tetragonal ? s.param("upf", "Si_compact.upf") : source_path("tests/data/pw/Si_nlcc.upf");
    auto si = std::make_shared<cpu::pw::UpfPseudopotential>(upf);
    cpu::pw::PW method({si}, 12, cpu::xc::XCType::PBE, pw::TS{}, true);
    const int transverse = (tetragonal ? 36 : 48) * n;
    method.set_grid({transverse, transverse, 48 * n});
    method.set_k_points({{2, 1, 1}, true, false});
    method.set_convergence(1e-6);
    method.set_max_iter(150);
    method.set_mixing(0.25);
    method.build(frame);
    // calc_energy always starts a new SCF, even on an unchanged frame.
    constexpr auto solve = [](cpu::pw::PW& pw, cpu::Frame& cell, BigInt steps) {
        for (BigInt i = 0; i < steps; ++i)
        {
            const auto& result = pw.calc_energy(cell);
            pw_si::require(result, "pw.si-ts-kpoints-cpu");
            if (!(result.ts_energy_ha < 0) || result.n_kpts != 2)
                throw std::runtime_error("expected TS dispersion on two k points");
        }
    };
    Timer<cpu::pw::PW, solve> timer(s, method, frame, 1);
    timer.warmup();
    timer.measure();
    const auto& last = method.last_result();
    // Quantum ESPRESSO 7.6 pw.x, 12/48 Ry, fixed occupations, nosym/noinv,
    // automatic 2 1 1 0 0 0, conv_thr=1e-6, TS threshold 1e-8. ! total energy [Ry].
    if (n == 2)
    {
        s.check_oracle("energy", last.energy_ha, (tetragonal ? -270.38311831 : -541.56624534) / 2, 1e-5, 0, "Ha",
                       "Quantum ESPRESSO 7.6");
    }
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("bands", 2 * frame.nlocal(), "count");
    s.metric("scf_iterations", last.iterations, "count");
    s.metric("energy_ha", last.energy_ha, "Ha");
    s.metric("ts_energy_ha", last.ts_energy_ha, "Ha");
}
} // namespace
