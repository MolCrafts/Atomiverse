/// @file
/// @brief Ground and frozen IMOM energies for a beta excitation of a water chain cation.
#include "atomiverse/cpu/scf/uks.h"
#include "water_chain.h"

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::scf;

ATV_PERF_CASE(s, {"scf.uks-beta-imom-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Aligned water chain cation, STO-3G, wB97X, Fine grid, beta HOMO to LUMO",
                  {"aligned"}})
{
    const int waters = s.size(8);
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
    if (waters == 8)
    {
        s.check_oracle("gap", result.delta_e_ev, 0.00013378542597266074, 1e-6, 0., "eV",
                       "PySCF 2.15.1, eight aligned waters, charge +1, wB97X/STO-3G level 3, beta 38 to 39");
    }
}
} // namespace
