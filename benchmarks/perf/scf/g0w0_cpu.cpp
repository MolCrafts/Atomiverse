/// @file benchmarks/perf/scf/g0w0_cpu.cpp
/// @brief RHF and the full linearized G0W0 spectrum on Cartesian STO-3G water chains.

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/scf/g0w0.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "water_chain.h"

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::scf;

ATV_PERF_CASE(s, {"scf.g0w0-linearized-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "RHF + spectral G0W0, STO-3G water chain",
                  {"linearized"},
                  0.03,
                  1e-4})
{
    const int waters = s.size(4);
    if (waters < 1 || waters > 32)
        throw UsageError("--size must be in [1, 32]");
    auto frame = water_chain::make(waters);
    G0W0Result last;
    auto run = [&] {
        RHF hf{BasisSet::STO3G, 0, 1e-11, water_chain::kMaxIterations};
        hf.set_convergence(1e-11, 1e-9);
        hf.calc_energy(frame);
        last = G0W0<RHF>{hf, true}.run();
    };
    s.warmup(run);
    s.measure(1, "call", run);
    const auto& qp = last.qp_energy_ha;
    const auto finite = [](double x) { return std::isfinite(x); };
    if (!last.converged || last.n_occ != 5 * waters || qp.size() != std::size_t{7} * waters || !last.z_factors ||
        last.z_factors->size() != qp.size() || !std::ranges::all_of(qp, finite) ||
        !std::ranges::all_of(*last.z_factors, finite))
        throw std::runtime_error("invalid linearized G0W0 spectrum");
    const auto lumo = static_cast<std::size_t>(last.n_occ);
    const double gap = (qp[lumo] - qp[lumo - 1]) * ATV::units::kHartreeInEv;
    s.check_invariant("gap", std::abs(last.gap_ev - gap), 1e-12, "eV", "LUMO minus HOMO in RHF order");
    s.metric("nao", qp.size(), "count");
    s.metric("nov", 10 * waters * waters, "count");
}
} // namespace
