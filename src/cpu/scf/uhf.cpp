/// @file cpu/scf/uhf.cpp
/// @brief UHF constructor defaults and occupation resolution. The nuclear
///        Hessian is `Hessian<UHF>` (`pyscf.hessian.uhf.Hessian`). The
///        shared driver loop lives in mean_field_method.cpp.

#include "atomiverse/cpu/scf/uhf.h"

#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/scf_guess.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV {
namespace cpu {
namespace scf {

UHF::UHF(BasisSet basis_in, int na, int nb, int charge_in, double tol_in,
         int max_iter_in)
    : MeanFieldMethod<UHF>(basis_in, charge_in), n_alpha(na), n_beta(nb) {
    spin_ = SpinType::Unrestricted;
    method_ = MeanFieldType::HF;
    init_guess = InitGuess::Hcore;
    damping_factor = 0.7;
    diis_max_vectors = 6;
    diis_start_iter = 5;
    tol = tol_in;
    max_iter = max_iter_in;
}
void UHF::resolve_occupation(int) {
    n_alpha_ = n_alpha;
    n_beta_ = n_beta;
}

SCFInitialGuess UHF::initial_density(const Frame& frame,
                                     RealMatrix* overlap) const {
    if (units::needs_conversion(frame, "electronic"))
        return initial_density(units::convert(frame, "electronic"), overlap);

    // Isolate the cold start from determinant, predictor and driver state.
    UHF start{basis, n_alpha, n_beta, charge};
    start.init_guess = init_guess;
    start.ghost_atoms = ghost_atoms;
    start.ecp = ecp;
    start.x2c = x2c;
    start.lindep_threshold = lindep_threshold;
    start.point_charges = point_charges;
    start.external_field = external_field;
    start.embed_self_energy = embed_self_energy;
    start.grid_level = grid_level;
    start.n_radial = n_radial;
    start.n_angular = n_angular;
    DriveOpts opts;
    opts.unwrap = false;
    opts.seed_only = true;
    // Same read-only Frame contract as run(const Frame&).
    start.drive_scf_core_(const_cast<Frame&>(frame), nullptr, opts);
    if (overlap)
        *overlap = std::move(start.S_);
    return {start.P_alpha_, start.P_beta_, true, true};
}

DeltaScfResult UHF::delta_scf(Frame& frame, int from, int to, MomStyle style,
                              const SCFInitialGuess* guess) {
    *has_result_sp_ = false;
    if (style != MomStyle::MOM && style != MomStyle::IMOM)
        throw std::invalid_argument(
            "UHF::delta_scf: style must be MomStyle::MOM or MomStyle::IMOM "
            "(Off is plain Aufbau and collapses non-Aufbau seeds)");
    if (n_alpha <= 0 || n_beta < 0)
        throw std::invalid_argument(
            "UHF::delta_scf: set n_alpha / n_beta before calling (got n_alpha="
            + std::to_string(n_alpha) + ", n_beta=" + std::to_string(n_beta)
            + ")");

    using Spin = SlaterDeterminant::Spin;
    struct RestoreState {
        UHF& method;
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

    // Closed-shell counts: warm-start UHF from a fresh RHF density so the
    // ground state lands on the RHF solution (PySCF pin path). For open
    // shells an explicit empty seed selects the configured initial guess
    // without warm-starting from a previous excited determinant.
    SCFInitialGuess ground_seed;
    if (!guess && n_alpha == n_beta) {
        RHF rhf{basis, charge, tol, max_iter};
        rhf.ghost_atoms = ghost_atoms;
        rhf.ecp = ecp;
        rhf.run(std::as_const(frame));
        if (!rhf.converged()) {
            throw std::runtime_error(
                "UHF::delta_scf: closed-shell RHF warm-start did not converge ("
                + rhf.stop_reason() + ")");
        }
        const RealMatrix Pa = rhf.determinant().density(Spin::alpha);
        ground_seed.P_alpha = Pa;
        ground_seed.P_beta = Pa;
        ground_seed.has_alpha = true;
        ground_seed.has_beta = true;
    }

    run(std::as_const(frame), guess ? guess : &ground_seed);
    if (!converged()) {
        throw std::runtime_error(
            "UHF::delta_scf: ground-state SCF did not converge ("
            + stop_reason() + ")");
    }
    const double e_gs = energy();
    const int ground_iterations = iterations();
    SlaterDeterminant det_ex =
        determinant().with_occupation(Spin::alpha, from, to);

    // Non-Aufbau density seed + frozen (IMOM) / live (MOM) reference.
    SCFInitialGuess seed;
    seed.P_alpha = det_ex.density(Spin::alpha);
    seed.P_beta = det_ex.density(Spin::beta);
    seed.has_alpha = true;
    seed.has_beta = true;
    set_mom_reference(det_ex);
    mom = style;
    run(frame, &seed);
    if (!converged())
        throw std::runtime_error(
            "UHF::delta_scf: excited-state MOM/IMOM SCF did not converge ("
            + stop_reason() + ")");

    DeltaScfResult out;
    out.ground_iterations = ground_iterations;
    out.e_ground = e_gs;
    out.e_excited = energy();
    out.delta_e_ev = (out.e_excited - out.e_ground) * units::kHartreeInEv;
    out.converged = true;
    out.iterations = iterations();
    restore.accepted = true;
    return out;
}

} // namespace scf
} // namespace cpu
} // namespace ATV
