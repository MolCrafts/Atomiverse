/// @file cpu/scf/uks.cpp
/// @brief UKS constructor defaults and occupation resolution. The nuclear
///        Hessian is `Hessian<UKS>` (analytic for pure molecular LSDA). The shared
///        driver loop lives in mean_field_method.cpp.

#include "atomiverse/cpu/scf/uks.h"

#include <stdexcept>
#include <string>

#include <utility>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/internal/uks_imom_root.h"
#include "atomiverse/cpu/scf/scf_guess.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "atomiverse/cpu/units/frame.h"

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

DeltaScfResult UKS::delta_scf(Frame& frame, int from, int to, SlaterDeterminant::Spin spin)
{
    *has_result_sp_ = false;
    if (vv10_)
        throw std::invalid_argument("UKS::delta_scf: VV10 supports the ground-state energy only");
    using Spin = SlaterDeterminant::Spin;
    if (spin != Spin::alpha && spin != Spin::beta)
        throw std::invalid_argument("UKS::delta_scf requires alpha or beta spin");
    const int occupied = spin == Spin::alpha ? n_alpha_ : n_beta_;
    if (from < 0 || from >= occupied || to < occupied)
        throw std::invalid_argument("UKS::delta_scf requires an occupied to virtual promotion in the selected spin");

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
    const auto det_ex = prepare_promotion_(from, to, seed, spin);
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
    internal::validate_imom_root(S_, det_ex, final_det, spin, from, to, out);
    // NOLINTNEXTLINE(clang-analyzer-deadcode.DeadStores): the scope guard reads it
    accepted = true;
    return out;
}

} // namespace ATV::cpu::scf
