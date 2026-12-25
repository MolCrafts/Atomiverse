#include "../../../tools/postg_oracle/atom_input.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "water_chain.h"
#include <chrono>

namespace {
using namespace atv_perf;
using namespace ATV::cpu::scf;
ATV_PERF_CASE(
    s, {"scf.xdm-cpu",
        Backend::cpu,
        Scope::warm_e2e,
        "Two-body molecular XDM on a fixed RHF/STO-3G water chain determinant",
        {"bj"},
        0.03,
        1e-4}) {
    const auto file = s.param("atoms", "");
    if (file.empty())
        throw UsageError("supply --param atoms=PATH from "
                         "tools/postg_oracle/export_atoms.f90");
    const int waters = s.size(4);
    if (waters < 1 || waters > 32)
        throw UsageError("--size must be in [1,32]");
    auto frame = water_chain::make(waters);
    XDM model(BasisSet::STO3G, 0.754, 1.102, postg_oracle::read_atoms(file));
    const auto start = std::chrono::steady_clock::now();
    RHF hf(BasisSet::STO3G, 0, water_chain::kScfTol,
           water_chain::kMaxIterations);
    hf.run(frame);
    if (!hf.converged())
        throw std::runtime_error("XDM benchmark RHF did not converge");
    s.metric(
        "orbital_preparation",
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count(),
        "s");
    s.metric("nao", 7 * waters, "count");
    s.metric("occupied", 5 * waters, "count");
    s.metric("grid_points", 194 * 140 * waters, "count");
    double energy = 0;
    auto run = [&] { energy = model.run(frame, hf.determinant()); };
    s.warmup(run);
    s.measure(1, "call", run);
    if (!std::isfinite(energy) || energy >= 0)
        throw std::runtime_error("invalid XDM energy");
    double residual = 0;
    for (int k = 0; k < 3; ++k) {
        double sum = 0;
        for (const auto& f : model.forces())
            sum += f[k];
        residual = std::max(residual, std::abs(sum));
    }
    s.check_invariant("net_force", residual, 1e-12, "Ha/Bohr",
                      "equal and opposite pair forces");
}
} // namespace
