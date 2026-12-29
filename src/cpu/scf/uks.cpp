/// @file cpu/scf/uks.cpp
/// @brief UKS constructor defaults and occupation resolution. The nuclear
///        Hessian is `Hessian<UKS>` (analytic for pure molecular LSDA). The shared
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

namespace ATV::cpu::scf
{

UKS::UKS(BasisSet basis, int n_alpha, int n_beta, xc::XCType xc, int charge)
    : UKS(basis, n_alpha, n_beta, std::make_shared<xc::BuiltinXc>(xc), charge)
{
}

UKS::UKS(BasisSet basis, int n_alpha, int n_beta, std::shared_ptr<const ATV::electronic::XcFunctional> functional,
         int charge)
    : MeanFieldMethod<UKS>(basis, charge)
{
    select_functional_(std::move(functional), ATV::electronic::XcSpin::Collinear);
    spin_ = SpinType::Unrestricted;
    method_ = MeanFieldType::KS;
    set_electrons_("UKS", n_alpha, n_beta);
    set_init_guess(InitGuess::Hcore);
    // Take the first density update undamped. Damping can stabilize a higher
    // SCF solution for the water radical cation.
    set_damping(xc_type_ == xc::XCType::WB97M ? 0.0 : 0.5);
    set_diis(6);
    set_convergence(1e-8);
}

DeltaScfResult UKS::delta_scf(Frame& frame, int from, int to)
{
    *has_result_sp_ = false;
    if (vv10_)
        throw std::invalid_argument("UKS::delta_scf: VV10 supports the ground-state energy only");
    if (from < 0 || from >= n_alpha_ || to < n_alpha_)
        throw std::invalid_argument("UKS::delta_scf requires an occupied to virtual alpha promotion");

    using Spin = SlaterDeterminant::Spin;
    bool accepted = false;
    const auto restore = promotion_scope_(frame, accepted);
    mom_ = MomStyle::Off;

    SCFInitialGuess ground_seed;
    calc_energy(std::as_const(frame), &ground_seed);
    if (!converged())
    {
        throw std::runtime_error("UKS::delta_scf: ground-state SCF did not converge (" + stop_reason() + ")");
    }
    const double e_gs = energy();
    const int ground_iterations = iterations();
    SCFInitialGuess seed;
    const auto det_ex = prepare_promotion_(from, to, seed);
    mom_ = MomStyle::IMOM;
    calc_energy(frame, &seed);
    if (!converged())
        throw std::runtime_error("UKS::delta_scf: excited-state IMOM SCF did not converge (" + stop_reason() + ")");

    DeltaScfResult out;
    out.ground_iterations = ground_iterations;
    out.e_ground = e_gs;
    out.e_excited = energy();
    out.delta_e_ev = (out.e_excited - out.e_ground) * units::kHartreeInEv;
    out.converged = true;
    out.iterations = iterations();

    const auto& final_det = determinant();
    if (final_det.n_electrons(Spin::alpha) != n_alpha_ || final_det.n_electrons(Spin::beta) != n_beta_)
        throw std::runtime_error("UKS::delta_scf: changed spin populations");
    // q(v) = (S v)^T P_alpha (S v) in the original ground MO basis.
    const auto& coefficients = final_det.coefficients(Spin::alpha);
    const auto& occupations = final_det.occupations(Spin::alpha);
    const auto projection = [&](int index) {
        const RealVector v = xt::linalg::dot(S_, xt::view(det_ex.coefficients(Spin::alpha), xt::all(), index));
        const RealVector overlaps = xt::linalg::dot(xt::transpose(coefficients), v);
        double q = 0;
        for (std::size_t i = 0; i < occupations.size(); ++i)
            q += occupations(i) * overlaps(i) * overlaps(i);
        return q;
    };
    out.particle_character = projection(to);
    out.hole_character = projection(from);
    if (!std::isfinite(out.delta_e_ev) || out.delta_e_ev <= 0 || !std::isfinite(*out.particle_character) ||
        !std::isfinite(*out.hole_character) || !(*out.particle_character > *out.hole_character))
        throw std::runtime_error("UKS::delta_scf: collapsed or ambiguous excited root");
    // NOLINTNEXTLINE(clang-analyzer-deadcode.DeadStores): the scope guard reads it
    accepted = true;
    return out;
}

} // namespace ATV::cpu::scf
