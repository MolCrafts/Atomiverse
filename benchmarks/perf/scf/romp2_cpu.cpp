/// @brief Fresh all-electron ROHF and semicanonical ROMP2 on a water chain with a terminal OH radical.
#include "atomiverse/cpu/scf/rohf.h"
#include "water_chain.h"

namespace
{
using namespace ATV::cpu::scf;
using namespace atv_perf;
namespace wc = atv_perf::water_chain;

// atv_perf run --case scf.romp2-cpu --size 29 --threads 1 (OH + 28 waters, 86 atoms, 202 AOs).
// Fresh Python calls with the settings below, best of five alternating pairs after warm-up,
// AMD EPYC 9655, one thread each. Atomiverse 0.1.0 ROMP2.calc_energy took 12.042749 s,
// PySCF 2.15.1 ROHF.kernel + mp.ROMP2.kernel(with_t2=False) took 106.291700 s.
ATV_PERF_CASE(s, {"scf.romp2-cpu", Backend::cpu, Scope::warm_e2e, "ROHF + semicanonical ROMP2", {"cold"}, 0.03, 1e-4})
{
    const int waters = s.size(8);
    if (waters < 1 || waters > 64 || wc::planned_bytes(7 * waters - 1) > 128.0 * (1ULL << 30))
        throw UsageError("water chain outside 128 GiB dense workspace budget");
    auto frame = wc::aligned(waters);
    // Replace the first water by a terminal OH radical, bond length 0.96966 Å.
    for (int i = 3; i < frame.nlocal(); ++i)
        frame.copy_row(i - 1, i);
    frame.set_nlocal(frame.nlocal() - 1);
    frame.span(ATV::kAtom_y)[1] = 0;
    frame.span(ATV::kAtom_z)[1] = -0.85236;
    MP2Result result;
    double energy = 0;
    int iterations = 0;
    const auto run = [&] {
        ROHF mf(BasisSet::STO3G, 5 * waters, 5 * waters - 1);
        mf.set_init_guess(InitGuess::MINAO);
        mf.set_damping(0);
        mf.set_diis(12, 1);
        mf.set_convergence(1e-12, 1e-10);
        mf.set_max_iter(wc::kMaxIterations);
        MP2 method(mf);
        method.set_semicanonical(true);
        result = method.calc_energy(frame);
        energy = mf.energy();
        iterations = mf.iterations();
    };
    s.warmup(run);
    s.measure(1, "call", run);
    const double sum = result.e_corr_os + result.e_corr_ss + result.e_corr_singles;
    if (!std::isfinite(sum) || !std::isfinite(result.e_tot) || std::abs(result.e_corr - sum) > 1e-10 ||
        std::abs(result.e_tot - energy - sum) > 1e-10)
        throw std::runtime_error("inconsistent semicanonical ROMP2 energy");
    s.metric("nao", 7 * waters - 1, "count");
    s.metric("iterations", iterations, "count");
    s.metric("e_rohf", energy, "Ha");
    s.metric("e_ss", result.e_corr_ss, "Ha");
    s.metric("e_os", result.e_corr_os, "Ha");
    s.metric("e_singles", result.e_corr_singles, "Ha");
    s.metric("e_corr", result.e_corr, "Ha");
    s.metric("e_tot", result.e_tot, "Ha");
}
} // namespace
