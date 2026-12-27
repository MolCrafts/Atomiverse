/// @file cpu/scf/uks.cpp
/// @brief UKS constructor defaults and occupation resolution. The nuclear
///        Hessian is `Hessian<UKS>` (FD of analytic forces). The shared
///        driver loop lives in mean_field_method.cpp.

#include "atomiverse/cpu/scf/uks.h"

#include <cmath>
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

#include <utility>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/scf_guess.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "atomiverse/cpu/units/frame.h"
#include <string>

namespace ATV {
namespace cpu {
namespace scf {

UKS::UKS(BasisSet basis_in, int na, int nb, xc::XCType xc_in, int charge_in)
    : UKS(basis_in, na, nb, std::make_shared<xc::BuiltinXc>(xc_in), charge_in) {
}

UKS::UKS(BasisSet basis_in, int na, int nb,
         std::shared_ptr<const ATV::electronic::XcFunctional> functional,
         int charge_in)
    : MeanFieldMethod<UKS>(basis_in, charge_in), n_alpha(na), n_beta(nb),
      xc(select_functional_(std::move(functional),
                            ATV::electronic::XcSpin::Collinear)) {
    spin_ = SpinType::Unrestricted;
    method_ = MeanFieldType::KS;
    xc_type_ = xc;
    init_guess = InitGuess::Hcore;
    // Match PySCF starting from the first density update. Damping can
    // stabilize a higher SCF solution for the water radical cation.
    damping_factor = xc == xc::XCType::WB97M ? 0.0 : 0.5;
    diis_max_vectors = 6;
    diis_start_iter = 1;
    tol = 1e-8;
}
void UKS::resolve_occupation(int) {
    xc_type_ = xc;
    n_alpha_ = n_alpha;
    n_beta_ = n_beta;
}

DeltaScfResult UKS::delta_scf(Frame& frame, int from, int to) {
    *has_result_sp_ = false;
    if (n_alpha <= 0 || n_beta < 0 || from < 0 || from >= n_alpha
        || to < n_alpha)
        throw std::invalid_argument(
            "UKS::delta_scf requires an occupied to virtual alpha promotion");

    using Spin = SlaterDeterminant::Spin;
    struct RestoreState {
        UKS& method;
        MomStyle style;
        RealMatrix alpha, beta;
        Frame& frame;
        double energy = frame.meta.get(kEnergy);
        double electronic = frame.meta.get(kEnergyElectronic);
        bool accepted = false;
        ~RestoreState() {
            if (!accepted) {
                *method.has_result_sp_ = false;
                frame.meta.get(kEnergy) = energy;
                frame.meta.get(kEnergyElectronic) = electronic;
            }
            method.mom = style;
            method.mom_ref_C_alpha_ = std::move(alpha);
            method.mom_ref_C_beta_ = std::move(beta);
        }
    } restore{*this, mom, std::move(mom_ref_C_alpha_),
              std::move(mom_ref_C_beta_), frame};
    mom = MomStyle::Off;

    SCFInitialGuess ground_seed;
    run(std::as_const(frame), &ground_seed);
    if (!converged()) {
        throw std::runtime_error(
            "UKS::delta_scf: ground-state SCF did not converge ("
            + stop_reason() + ")");
    }
    const double e_gs = energy();
    const int ground_iterations = iterations();
    SlaterDeterminant det_ex =
        determinant().with_occupation(Spin::alpha, from, to);

    // Non-Aufbau density seed + frozen reference.
    SCFInitialGuess seed;
    seed.P_alpha = det_ex.density(Spin::alpha);
    seed.P_beta = det_ex.density(Spin::beta);
    seed.has_alpha = true;
    seed.has_beta = true;
    set_mom_reference(det_ex);
    mom = MomStyle::IMOM;
    run(frame, &seed);
    if (!converged())
        throw std::runtime_error(
            "UKS::delta_scf: excited-state MOM/IMOM SCF did not converge ("
            + stop_reason() + ")");

    DeltaScfResult out;
    out.ground_iterations = ground_iterations;
    out.e_ground = e_gs;
    out.e_excited = energy();
    out.delta_e_ev = (out.e_excited - out.e_ground) * units::kHartreeInEv;
    out.converged = true;
    out.iterations = iterations();

    const auto& final_det = determinant();
    if (final_det.n_electrons(Spin::alpha) != n_alpha
        || final_det.n_electrons(Spin::beta) != n_beta)
        throw std::runtime_error("UKS::delta_scf: changed spin populations");
    // q(v) = (S v)^T P_alpha (S v) in the original ground MO basis.
    const auto density = final_det.density(Spin::alpha);
    const auto projection = [&](int index) {
        const RealVector v = xt::linalg::dot(
            S_, xt::view(det_ex.coefficients(Spin::alpha), xt::all(), index));
        return xt::linalg::dot(v, xt::linalg::dot(density, v))();
    };
    out.particle_character = projection(to);
    out.hole_character = projection(from);
    if (!std::isfinite(out.delta_e_ev) || out.delta_e_ev <= 0
        || !std::isfinite(*out.particle_character)
        || !std::isfinite(*out.hole_character)
        || !(*out.particle_character > *out.hole_character))
        throw std::runtime_error(
            "UKS::delta_scf: collapsed or ambiguous excited root");
    restore.accepted = true;
    return out;
}

} // namespace scf
} // namespace cpu
} // namespace ATV
