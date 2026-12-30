/// @file cpu/scf/uhf.cpp
/// @brief UHF constructor defaults and occupation resolution. The nuclear
///        Hessian is `Hessian<UHF>`. The shared driver loop lives in
///        mean_field_method.cpp.

#include "atomiverse/cpu/scf/uhf.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/internal/basis_workspace.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/scf_guess.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::scf
{

UHF::UHF(BasisSet basis, int n_alpha, int n_beta, int charge, double tol, int max_iter)
    : MeanFieldMethod<UHF>(basis, charge)
{
    spin_ = SpinType::Unrestricted;
    method_ = MeanFieldType::HF;
    set_electrons_("UHF", n_alpha, n_beta);
    set_init_guess(InitGuess::Hcore);
    set_damping(0.7);
    set_diis(6, 5);
    set_convergence(tol);
    set_max_iter(max_iter);
}

RealMatrix UHF::occupied_coefficients(SlaterDeterminant::Spin spin) const
{
    if (!has_result() || !converged())
        throw std::logic_error("UHF occupied coefficients require a converged calculation");
    if (determinant().n_electrons(spin) == 0)
        return RealMatrix::from_shape({determinant().coefficients(spin).shape(0), 0});
    auto c = internal::gather_occupied_columns(determinant(), spin);
    if (basis_ == BasisSet::STO3G)
    {
        // UHF uses normalized contractions. In the original basis the
        // coefficient of chi_i is C_i / sqrt(<chi_i|chi_i>).
        AtomList atoms;
        atoms.atoms = ints_atoms_;
        atoms.basis_z = sto3g_basis_z_;
        const ShellList raw(atoms, basis_);
        for (size_t i = 0; i < raw.shells.size(); ++i)
        {
            const auto& shell = raw.shells[i];
            const double scale = 1. / std::sqrt(native::overlap(shell, shell));
            for (size_t j = 0; j < c.shape(1); ++j)
                c(i, j) *= scale;
        }
    }
    return c;
}

SCFInitialGuess UHF::initial_density(const Frame& frame, RealMatrix* overlap) const
{
    UHF start{basis_, n_alpha_, n_beta_, charge_};
    start.cold_start_(*this, frame, overlap);
    return {start.P_alpha_, start.P_beta_, true, true};
}

DeltaScfResult UHF::delta_scf(Frame& frame, int from, int to, MomStyle style, const SCFInitialGuess* guess)
{
    *has_result_sp_ = false;
    if (style != MomStyle::MOM && style != MomStyle::IMOM)
    {
        throw std::invalid_argument("UHF::delta_scf: style must be MomStyle::MOM or MomStyle::IMOM "
                                    "(Off is plain Aufbau and collapses non-Aufbau seeds)");
    }
    if (n_alpha_ == 0)
        throw std::invalid_argument("UHF::delta_scf: the promotion needs an alpha electron (n_alpha = 0)");

    using Spin = SlaterDeterminant::Spin;
    bool accepted = false;
    const auto restore = promotion_scope_(frame, accepted);
    mom_ = MomStyle::Off;

    // Closed-shell counts: warm-start UHF from a fresh RHF density so the
    // ground state lands on the RHF solution. For open shells an explicit empty
    // seed selects the configured initial guess without warm-starting from a
    // previous excited determinant.
    SCFInitialGuess ground_seed;
    if (!guess && n_alpha_ == n_beta_)
    {
        RHF rhf{basis_, charge_, tol_, max_iter_};
        rhf.set_ghost_atoms(ghost_atoms_);
        rhf.set_ecp(ecp_);
        rhf.calc_energy(std::as_const(frame));
        if (!rhf.converged())
        {
            throw std::runtime_error("UHF::delta_scf: closed-shell RHF warm-start did not converge (" +
                                     rhf.stop_reason() + ")");
        }
        const RealMatrix Pa = rhf.determinant().density(Spin::alpha);
        ground_seed.P_alpha = Pa;
        ground_seed.P_beta = Pa;
        ground_seed.has_alpha = true;
        ground_seed.has_beta = true;
    }

    calc_energy(std::as_const(frame), guess ? guess : &ground_seed);
    if (!converged())
    {
        throw std::runtime_error("UHF::delta_scf: ground-state SCF did not converge (" + stop_reason() + ")");
    }
    const double e_gs = energy();
    const int ground_iterations = iterations();
    SCFInitialGuess seed;
    prepare_promotion_(from, to, seed);
    mom_ = style;
    calc_energy(frame, &seed);
    if (!converged())
        throw std::runtime_error("UHF::delta_scf: excited-state MOM/IMOM SCF did not converge (" + stop_reason() + ")");

    DeltaScfResult out;
    out.ground_iterations = ground_iterations;
    out.e_ground = e_gs;
    out.e_excited = energy();
    out.delta_e_ev = (out.e_excited - out.e_ground) * units::kHartreeInEv;
    out.converged = true;
    out.iterations = iterations();
    // NOLINTNEXTLINE(clang-analyzer-deadcode.DeadStores): the scope guard reads it
    accepted = true;
    return out;
}

} // namespace ATV::cpu::scf
