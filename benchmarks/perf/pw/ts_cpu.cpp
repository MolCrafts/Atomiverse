/// @brief Public self-consistent TS solve on diamond silicon at Gamma.
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "si_supercell.h"

namespace {
using namespace ATV;
using namespace atv_perf;
using namespace atv_perf::pw_si;
ATV_PERF_CASE(s, {"pw.si-ts-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "CPU plane-wave PBE with TS on diamond silicon",
                  {"pbe-ts"},
                  0.03,
                  1e-3}) {
    const int n = size_of(s);
    auto frame = make_si_supercell(n);
    // Break the degeneracies of the ideal conventional cell.
    frame.span(kAtom_x)[0] += 0.04;
    frame.span(kAtom_y)[0] += 0.02;
    auto si = std::make_shared<cpu::pw::UpfPseudopotential>(
        source_path("regressions/pw/nlcc/Si.upf"));
    cpu::pw::PW method({si}, 12, 1, cpu::xc::XCType::PBE, ATV::pw::TS{});
    method.smearing = electronic::Smearing::fermi_dirac;
    method.fft_grid = {48 * n, 48 * n, 48 * n};
    method.max_iter = 150;
    method.mix_beta = 0.25;
    method.build(frame);
    s.warmup([&] { method.run(frame); });
    s.measure(1, "call", [&] { method.run(frame); });
    const auto& last = method.last_result();
    require(last, "pw.si-ts-cpu");
    if (!(last.ts_energy_ha < 0))
        throw std::runtime_error("missing TS energy");
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("bands", 2 * frame.nlocal() + method.extra_bands, "count");
    s.metric("fft_edge", 48 * n, "points");
    s.metric("scf_iterations", last.iterations, "count");
    s.metric("ts_energy_ha", last.ts_energy_ha, "Ha");
}
} // namespace
