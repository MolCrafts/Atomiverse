/// Fixed-occupation ground state and four Berry strings along the third axis.
/// atv_perf run --case pw.berry-cpu --size 1 --param layers=2 --threads 1
/// Si16, fixed LSDA, 15/60 Ry, 32x32x64 FFT, Gamma SCF (32 bands), 33 bands on 2x2 strings.
/// QE 7.6 pw.x SCF + lberry NSCF, gdir=3, nppstr=9, conv_thr=1e-10, diago_thr_init=1e-12.
/// NSCF used CG (diago_cg_maxiter=200) because Davidson left an unconverged state.
/// AMD EPYC 9655, one active thread each, best of five alternating calls after warm-up.
/// Native 14.7947 s, Python 16.6483 s, Quantum ESPRESSO 58.5337 s.
#include "atomiverse/cpu/planewave/berry_polarization.h"
#include "si_supercell.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(
    s, {"pw.berry-cpu", Backend::cpu, Scope::warm_e2e, "Diamond silicon, Berry polarization including SCF", {"lsda"}})
{
    const int n = pw_si::size_of(s);
    const double requested = s.param_number("layers", n);
    if (!(requested >= 1 && requested <= 4) || requested != std::floor(requested))
        throw UsageError("--param layers must be in [1, 4]");
    const auto layers = static_cast<int>(requested);
    const auto frame = pw_si::make_si_supercell(n, layers);
    cpu::pw::PW method{{std::make_shared<cpu::pw::UpfPseudopotential>(source_path("tests/data/pw/Si_lda_nc.upf"))},
                       15,
                       cpu::xc::XCType::LSDA};
    method.set_k_points({{1, 1, 1}, true, false});
    method.set_grid({32 * n, 32 * n, 32 * layers});
    method.set_mixing(0.3);
    method.set_max_iter(100);
    method.set_convergence(1e-6);
    cpu::pw::BerryPolarization berry;
    berry.set_directions({false, false, true});
    berry.set_strings(2, 8);
    cpu::pw::BerryPolarizationResult result;
    const auto sample = [&] {
        result = berry.compute(method, frame);
        if (!result.scf_converged || !std::isfinite(result.energy_ry))
            throw std::runtime_error("Berry polarization SCF failed to converge");
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("energy", result.energy_ry, "Ry");
    s.check_invariant("polarization", result.p_frac[2], 1e-4, "e",
                      "The conventional diamond cell has zero total polarization modulo 2 e");
}
} // namespace
