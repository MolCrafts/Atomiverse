/// One fixed-occupation ground state and its finite-q phonon response.
#include "atomiverse/cpu/planewave/dfpt_phonon.h"
#include "si_supercell.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(
    s, {"pw.dfpt-cpu", Backend::cpu, Scope::warm_e2e, "Diamond silicon, direct finite-q Sternheimer phonons", {"lsda"}})
{
    const int n = pw_si::size_of(s);
    const auto frame = pw_si::make_si_supercell(n);
    cpu::pw::PW method{{std::make_shared<cpu::pw::UpfPseudopotential>(source_path("tests/data/pw/Si_lda_nc.upf"))},
                       10,
                       cpu::xc::XCType::LSDA};
    method.set_k_points({{1, 1, 1}, true, false});
    method.set_grid({24 * n, 24 * n, 24 * n});
    method.set_convergence(1e-10);
    method.set_max_iter(200);
    cpu::pw::DfptPhonon phonon;
    phonon.set_mixing(.7);
    double asymmetry = 0;
    const auto sample = [&] {
        phonon.set_q({.13, .21, 0});
        const auto result = phonon.compute(method, frame);
        if (!result.scf_converged || !result.response_converged || !std::isfinite(result.frequencies(0)))
            throw std::runtime_error("PW phonons failed to converge");
        asymmetry = result.max_asymmetry;
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    s.metric("atoms", frame.nlocal(), "count");
    s.check_invariant("asymmetry", asymmetry, 1e-3, "eV/A^2",
                      "Hermiticity before projection at the response tolerance");
}
} // namespace
