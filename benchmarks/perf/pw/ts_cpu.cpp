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

ATV_PERF_CASE(s, {"pw.si-ts-kpoints-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Fixed-occupation PBE with TS on a full 2x1x1 silicon mesh",
                  {"pbe-ts"},
                  0.03,
                  1e-3})
{
    using namespace ATV;
    const int n = pw_si::size_of(s);
    auto frame = pw_si::make_si_supercell(n);
    frame.span(kAtom_x)[0] += 0.04;
    frame.span(kAtom_y)[0] += 0.02;
    auto si = std::make_shared<cpu::pw::UpfPseudopotential>(source_path("tests/data/pw/Si_nlcc.upf"));
    cpu::pw::PW method({si}, 12, cpu::xc::XCType::PBE, pw::TS{}, true);
    method.set_grid({48 * n, 48 * n, 48 * n});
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
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("bands", 2 * frame.nlocal(), "count");
    s.metric("scf_iterations", last.iterations, "count");
    s.metric("energy_ha", last.energy_ha, "Ha");
    s.metric("ts_energy_ha", last.ts_energy_ha, "Ha");
}
} // namespace
