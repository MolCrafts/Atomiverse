/// Conventional diamond Si, direct finite q or restricted Gamma response.
/// atv_perf run --case pw.dfpt-cpu --variant lsda --threads 1
/// Si8, LSDA 10/40 Ry, q=(0.13,0.21,0), one AMD EPYC 9655 thread.
/// 10.1032 s vs Quantum ESPRESSO 7.6 PW + PH 16.6018 s (d83fd054b).
/// Si8, 64 bands, 24³ FFT, LSDA, MP3 at 0.15 Ry, 10 Ry cutoff, no ASR.
/// OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 atv_perf run --case pw.dfpt-cpu --variant mp3 --warmup 0 --repeats 1
/// Five alternating pairs after warm-up on AMD EPYC 9655, six threads.
/// Best 7.78533 s vs Quantum ESPRESSO 7.6 PW + PH 42.6614 s (ngauss=3
/// at both input boundaries, conv_thr=1e-13, tr2_ph=1e-16, nosym).
/// Python DfptPhonon.compute(pw, frame), Al16 fcc 2×2×1, Γ, LSDA, MP2
/// 0.08 Ry, 64 bands, 10 Ry, 36×36×18, same setup on one thread.
/// Best 32.1943 s vs Quantum ESPRESSO 7.6 PW + PH 50.5493 s (ngauss=2).
/// Al8 fcc 2×1×1, 32 bands, 36×18×18, otherwise identical.
/// Best 3.56998 s vs Quantum ESPRESSO 7.6 PW + PH 7.19196 s.
#include "atomiverse/cpu/planewave/dfpt_phonon.h"
#include "si_supercell.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"pw.dfpt-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Diamond silicon, direct finite q or signed MP Gamma",
                  {"lsda", "mp2", "mp3"}})
{
    const int n = pw_si::size_of(s);
    const auto frame = pw_si::make_si_supercell(n);
    const bool direct = s.variant() == "lsda";
    cpu::pw::PW method{{std::make_shared<cpu::pw::UpfPseudopotential>(source_path("tests/data/pw/Si_lda_nc.upf"))},
                       10,
                       cpu::xc::XCType::LSDA};
    method.set_k_points({{1, 1, 1}, true, false});
    method.set_grid({24 * n, 24 * n, 24 * n});
    method.set_convergence(1e-10);
    method.set_max_iter(200);
    cpu::pw::DfptPhonon phonon;
    phonon.set_mixing(.7);
    if (direct)
    {
        phonon.set_q({.13, .21, 0});
    }
    else
    {
        method.set_smearing(electronic::Smearing::methfessel_paxton, .15, s.variant() == "mp2" ? 2 : 3);
        method.set_extra_bands(6 * frame.nlocal());
    }
    double optical = 0;
    double asymmetry = 0;
    const auto sample = [&] {
        const auto result = phonon.compute(method, frame);
        optical = result.frequencies.back();
        if (!result.scf_converged || !result.response_converged || !std::isfinite(result.frequencies(0)) ||
            !std::isfinite(optical))
        {
            throw std::runtime_error("PW phonons failed to converge");
        }
        asymmetry = result.max_asymmetry;
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("highest_frequency", optical, "cm^-1");
    s.check_invariant(direct ? "asymmetry" : "reciprocity", asymmetry, 1e-3, "eV/A^2",
                      "Hermiticity before projection at the response tolerance");
}
} // namespace
