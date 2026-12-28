/// @file cpu/planewave/internal/ground_state.cpp
/// @brief Ground state for calculations on a frozen plane-wave Hamiltonian.

#include "atomiverse/cpu/planewave/internal/ground_state.h"

#include "atomiverse/cpu/planewave/internal/poisson.h"
#include "atomiverse/cpu/planewave/internal/veff_builder.h"
#include "atomiverse/cpu/planewave/internal/xc_builder.h"

#include <stdexcept>
#include <utility>
#include <variant>

namespace ATV {
namespace cpu {
namespace pw {
namespace internal {

void require_secondary_scf(const PW& method) {
    if (std::holds_alternative<ATV::pw::TS>(method.dispersion))
        throw std::invalid_argument(
            "PW TS supports only ground-state PW solves");
}

PW copy_pw_params(const PW& m) {
    // Share immutable potential physics; never share electronic solve state.
    PW p(m.potentials, m.ecut_ry, m.k_mesh, m.xc, m.dispersion, m.rounded_pw92,
         m.ecutrho_ry);
    // SCF control
    p.tol = m.tol;
    p.max_iter = m.max_iter;
    p.mix_beta = m.mix_beta;
    p.pulay_depth = m.pulay_depth;
    // Hamiltonian / occupations
    p.spin_polarized = m.spin_polarized;
    p.multiplicity = m.multiplicity;
    p.smearing = m.smearing;
    p.degauss = m.degauss;
    p.mp_order = m.mp_order;
    p.extra_bands = m.extra_bands;
    p.fft_grid = m.fft_grid;
    return p;
}

GroundState solve_ground_state(const cpu::Frame& frame, const PW& method) {
    require_secondary_scf(method);
    PW solver = copy_pw_params(method);
    solver.calc_energy(frame);

    GroundState out;
    out.scf = std::move(solver.result_);
    out.setup = std::move(solver.setup_);
    out.workspace = std::move(solver.workspace_);
    auto& ws = *out.workspace;
    ws.bind({out.setup->gv0});
    ws.wfc.resize({std::size_t(0)});
    ws.wfc_k.clear();

    PoissonSolver poisson;
    XCBuilder xc(method.rounded_pw92);
    xc.configure_spin(method);
    VeffBuilder veff;
    xc.prepare(ws);
    veff.prepare(ws);
    if (ws.nspin == 1) {
        poisson.step(ws);
        xc.step(ws, method.xc);
        veff.step(ws);
        out.v_eff_r.push_back(ws.V_eff_r);
        return out;
    }
    ws.rho_G = ws.rho_spin_G[0] + ws.rho_spin_G[1];
    poisson.step(ws);
    xc.step_spin(ws, method.xc);
    for (const auto& channel : ws.V_xc_spin_G) {
        ws.V_xc_G = channel;
        veff.step(ws);
        out.v_eff_r.push_back(ws.V_eff_r);
    }
    ws.V_eff_r = out.v_eff_r.front();
    return out;
}

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
