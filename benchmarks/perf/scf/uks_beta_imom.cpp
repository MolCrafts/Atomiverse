/// @file
/// @brief Ground and frozen IMOM energies for a beta excitation of a water chain cation.
#include "atomiverse/cpu/scf/uks.h"
#include "water_chain.h"

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::scf;

// atv_perf run --case scf.uks-beta-imom-cpu --size 7 --threads 1 --repeats 5
// Seven aligned waters (+1), 49 AOs, beta 33 to 34, wB97X/STO-3G, level 3.
// AMD EPYC 9655, one thread, best of five after warm-up. Native 13.7489 s.
// Alternating fresh UKS.delta_scf (13.8451 s) and PySCF 2.15.1 UKS kernel
// plus mom_occ_ with the promoted density (58.1303 s), thresholds 1e-11 and 1e-8.
ATV_PERF_CASE(s, {"scf.uks-beta-imom-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Aligned water chain cation, STO-3G, wB97X, Fine grid, beta HOMO to LUMO",
                  {"aligned"}})
{
    const int waters = s.size(7);
    if (waters < 1)
        throw UsageError("--size must be positive");
    const int beta = 5 * waters - 1;
    auto frame = water_chain::aligned(waters);
    DeltaScfResult result;
    auto run = [&] {
        UKS method{BasisSet::STO3G, beta + 1, beta, ATV::cpu::xc::XCType::WB97X, 1};
        method.set_grid(GridLevel::Fine);
        method.set_convergence(1e-11, 1e-8);
        method.set_max_iter(200);
        method.set_init_guess(InitGuess::MINAO);
        method.set_damping(0.);
        method.set_diis(8, 1);
        result = method.delta_scf(frame, beta - 1, beta, SlaterDeterminant::Spin::beta);
    };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("nao", 7 * waters, "count");
    s.metric("ground_iterations", result.ground_iterations, "count");
    s.metric("excited_iterations", result.iterations, "count");
    s.check_invariant("gap_identity",
                      std::abs(result.delta_e_ev - (result.e_excited - result.e_ground) * 27.211386245988), 1e-10, "eV",
                      "Vertical gap from the two total energies");
    if (waters == 7)
    {
        s.check_oracle("gap", result.delta_e_ev, 2.9092483453456497, 1e-6, 0., "eV",
                       "PySCF 2.15.1, seven aligned waters, charge +1, wB97X/STO-3G level 3, beta 33 to 34");
    }
}
} // namespace
