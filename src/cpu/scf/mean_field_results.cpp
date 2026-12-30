/// @file src/cpu/scf/mean_field_results.cpp
/// @brief Converged results of `MeanFieldMethod<D>`: canonical orbitals, determinant, gradient, forces.

#include "atomiverse/cpu/scf/methods.h"

#include <array>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <type_traits>

#include <xtensor/views/xview.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/rhf_reflection.h"
#include "atomiverse/cpu/scf/dftd4.h"
#include "atomiverse/cpu/scf/internal/gradient.h"
#include "atomiverse/cpu/scf/internal/hamiltonian_builder.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/level_shift.h"
#include "atomiverse/cpu/scf/internal/orbital_canonicalization.h"
#include "atomiverse/cpu/scf/spin_analysis.h"

namespace ATV::cpu::scf
{

template <typename D>
double MeanFieldMethod<D>::nonlocal_energy() const
{
    if (!has_result())
        throw std::logic_error("MeanFieldMethod::nonlocal_energy: requires a converged result");
    return e_nlc_;
}

template <typename D>
bool MeanFieldMethod<D>::level_shift_active_() const
{
    return std::abs(level_shift_) > internal::kLevelShiftSkipThreshold;
}

template <typename D>
void MeanFieldMethod<D>::canonicalize_converged_(const internal::IntegralView& ints)
{
    // A stationary occupied projector does not constrain the eigenvalues
    // of the extrapolated Fock, particularly for an empty spin channel.
    // Keep the accepted density and diagonalize the physical blocks for
    // response. Shifted and SOSCF HF finishes rediagonalize below.
    const bool ordinary_uhf = std::is_same_v<D, UHF> && !level_shift_active_() && !soscf_active_;
    if ((!is_hf_ || ordinary_uhf) && spin_ != SpinType::RestrictedOpen && mom_ == MomStyle::Off)
    {
        internal::semicanonicalize(fock_stage_->physical_alpha_, C_alpha_, eig_alpha_, n_alpha_);
        if (restricted_)
        {
            C_beta_ = C_alpha_;
            eig_beta_ = eig_alpha_;
        }
        else
        {
            internal::semicanonicalize(fock_stage_->physical_beta_, C_beta_, eig_beta_, n_beta_);
        }
    }
    else if (level_shift_active_() || soscf_active_)
    {
        internal::HamiltonianBuilder deshift;
        // Same ri/aux as the loop's Fock build: the de-shifted orbital
        // energies must diagonalize the SAME (possibly fitted) Fock the
        // SCF converged, or ε would carry the fit error as an artifact.
        deshift.prepare(ints, is_hf_, xc_type_, exact_exchange_.value_or(-1.0), grid_level_, n_radial_, n_angular_,
                        /*fixed_grid=*/nullptr, ri_, aux_basis_, coulomb_, cfmm_order_, cfmm_threshold_, max_memory_mb_,
                        mpi_, vv10_);
        internal::FockResult fock = deshift.step(ints, restricted_, P_alpha_, P_beta_, xc_functional_.get());
        std::tie(eig_alpha_, C_alpha_) = diagonalize_(fock.F_alpha);
        if (restricted_)
        {
            eig_beta_ = eig_alpha_;
            C_beta_ = C_alpha_;
        }
        else
        {
            std::tie(eig_beta_, C_beta_) = diagonalize_(fock.F_beta);
        }
        // Deshifting changes the orbital order. Select again in that basis.
        if (mom_ != MomStyle::Off)
        {
            density_stage_->select_(C_alpha_, mom_ref_C_alpha_, n_alpha_, density_stage_->alpha_);
            if (!restricted_)
                density_stage_->select_(C_beta_, mom_ref_C_beta_, n_beta_, density_stage_->beta_);
        }
    }
}

template <typename D>
void MeanFieldMethod<D>::publish_determinant_()
{
    // Publish the wavefunction: assign into the stable shared slot (the
    // handle-before-run contract). Preserve the density stage's MO indices.
    const int n_mo = static_cast<int>(C_alpha_.shape()[1]);
    const bool locked = mom_ != MomStyle::Off;
    auto occupations = [&](int count, const auto& selected) -> RealVector {
        if (locked)
            return selected.mask;
        RealVector f = xt::zeros<double>({n_mo});
        for (int i = 0; i < count && i < n_mo; ++i)
            f(i) = 1.0;
        return f;
    };
    const auto& alpha = density_stage_->alpha_;
    const auto& beta = density_stage_->beta_;
    const RealVector f_alpha = occupations(n_alpha_, alpha);
    if (spin_ == SpinType::Generalized)
    {
        // Spinor determinant: one channel, N electrons aufbau over the 2n
        // spinors (n_alpha_ carries the total N for the generalized form).
        *det_sp_ = SlaterDeterminant(SlaterDeterminant::Generalized{}, C_alpha_, eig_alpha_, f_alpha, n_alpha_);
    }
    else if (restricted_)
    {
        *det_sp_ = SlaterDeterminant(C_alpha_, eig_alpha_, f_alpha, n_alpha_);
    }
    else
    {
        const RealVector f_beta = occupations(n_beta_, beta);
        *det_sp_ = SlaterDeterminant(C_alpha_, eig_alpha_, f_alpha, n_alpha_, C_beta_, eig_beta_, f_beta, n_beta_);
        det_sp_->set_spin_contamination(compute_spin_contamination(
            locked ? alpha.occupied : C_alpha_, locked ? beta.occupied : C_beta_, S_, n_alpha_, n_beta_));
    }
}

template <typename D>
void MeanFieldMethod<D>::compute_gradient_(const Frame& frame, bool did_converge)
{
    const bool fitted = ri_ != RI::None || coulomb_ == Coulomb::RI;
    bool molecular_hf = std::is_same_v<D, UHF>;
    if constexpr (std::is_same_v<D, RHF>)
        molecular_hf = !static_cast<const D*>(this)->periodic();
    if (fitted && (ri_ != RI::JK || !molecular_hf))
    {
        throw std::runtime_error(
            "MeanFieldMethod: analytic forces with density fitting require molecular RHF or UHF and RI::JK.");
    }
    // The D4 flag carries into the gradient: `e_total_` above
    // already includes E_disp, so the force must include −∂E_disp/∂R.
    internal::ScfGradient gradient{method_,        spin_,      xc_type_,    grid_level_,
                                   n_radial_,      n_angular_, dispersion_, xc_functional_.get(),
                                   exact_exchange_};
    // Fresh view after env (embed/field/solvent) was written onto storage —
    // IntegralView scalars (V_nuc, embed_self_energy, …) are by value and
    // the prologue view is stale for those; refs alone are not enough.
    // DIIS can change orbital energies even at a stationary projector.
    // Contract the physical Fock in the accepted occupied space for the
    // Pulay weight. Shifted and SOSCF finishes already rediagonalize.
    const bool molecular_aufbau = molecular_hf && did_converge && mom_ == MomStyle::Off;
    if (fitted || (molecular_aufbau && !level_shift_active_() && !soscf_active_))
    {
        const auto ints = integral_view_();
        const auto occupied = [&](const RealMatrix& C, int count, const auto& selection) -> RealMatrix {
            if (mom_ != MomStyle::Off)
                return selection.occupied;
            return xt::view(C, xt::all(), xt::range(0, count));
        };
        auto alpha = occupied(C_alpha_, n_alpha_, density_stage_->alpha_);
        auto beta = restricted_ ? RealMatrix{} : occupied(C_beta_, n_beta_, density_stage_->beta_);
        // The multiplier contraction allows an empty second channel.
        const bool reverse = !restricted_ && n_alpha_ == 0;
        if (reverse)
            std::swap(alpha, beta);
        const auto& fa = reverse ? fock_stage_->physical_beta_ : fock_stage_->physical_alpha_;
        const auto& fb = reverse ? fock_stage_->physical_alpha_ : fock_stage_->physical_beta_;
        xt::xtensor<double, 2> two_e;
        if (fitted)
            two_e = fock_stage_->hamiltonian_.fit().jk_gradient(ints, alpha, restricted_ ? nullptr : &beta);
        const RealMatrix empty;
        last_grad_ = gradient.compute_at_density(frame, ints, alpha, fa, beta, restricted_ ? empty : fb, e_total_,
                                                 fitted ? &two_e : nullptr);
    }
    else
    {
        last_grad_ = gradient.compute(frame, integral_view_(), *det_sp_, e_total_);
    }
    if constexpr (std::is_same_v<D, RHF>)
    {
        if (molecular_aufbau && external_field_ == std::array<double, 3>{} && point_charges_.empty() &&
            ghost_atoms_.empty() && solvent_eps_ == 0)
        {
            for (int d = 0; d < 3; ++d)
            {
                ATV::scf::internal::project_rhf_reflection(
                    static_cast<int>(ints_atoms_.size()), d, [&](int i) { return ints_atoms_[i].pos; },
                    [&](int i) { return ints_atoms_[i].Z; }, [&](int i) -> double& { return last_grad_.forces(i, d); });
            }
        }
    }
    // Republish embedding-site forces for the public accessor.
    embed_site_forces_.clear();
    if (last_grad_.embedding_forces.size() > 0)
    {
        const int nc = static_cast<int>(last_grad_.embedding_forces.shape(0));
        embed_site_forces_.resize(static_cast<std::size_t>(nc));
        for (int c = 0; c < nc; ++c)
        {
            embed_site_forces_[static_cast<std::size_t>(c)] = {last_grad_.embedding_forces(c, 0),
                                                               last_grad_.embedding_forces(c, 1),
                                                               last_grad_.embedding_forces(c, 2)};
        }
    }
}

template <typename D>
void MeanFieldMethod<D>::publish_forces_(Frame& frame, bool accumulate) const
{
    const int natm = frame.nlocal();
    AccReal* __restrict fx = frame.span(kAtom_fx);
    AccReal* __restrict fy = frame.span(kAtom_fy);
    AccReal* __restrict fz = frame.span(kAtom_fz);
    // `accumulate` (the in-plan entry) vs overwrite (the standalone
    // entries) — see DriveOpts::accumulate. `kEnergyElectronic` carries
    // this method's own share and is written with the SAME operator as
    // `kEnergy`, so the per-term key never drifts from the total.
    if (accumulate)
    {
        for (int A = 0; A < natm; ++A)
        {
            fx[A] += last_grad_.forces(A, 0);
            fy[A] += last_grad_.forces(A, 1);
            fz[A] += last_grad_.forces(A, 2);
        }
        frame.meta.get(kEnergy) += last_grad_.energy;
        frame.meta.get(kEnergyElectronic) += last_grad_.energy;
    }
    else
    {
        for (int A = 0; A < natm; ++A)
        {
            fx[A] = last_grad_.forces(A, 0);
            fy[A] = last_grad_.forces(A, 1);
            fz[A] = last_grad_.forces(A, 2);
        }
        frame.meta.get(kEnergy) = last_grad_.energy;
        frame.meta.get(kEnergyElectronic) = last_grad_.energy;
    }
}

#define ATV_INST_MEAN_FIELD(T)                                                                                         \
    template double MeanFieldMethod<T>::nonlocal_energy() const;                                                       \
    template bool MeanFieldMethod<T>::level_shift_active_() const;                                                     \
    template void MeanFieldMethod<T>::canonicalize_converged_(const internal::IntegralView& ints);                     \
    template void MeanFieldMethod<T>::publish_determinant_();                                                          \
    template void MeanFieldMethod<T>::compute_gradient_(const Frame& frame, bool did_converge);                        \
    template void MeanFieldMethod<T>::publish_forces_(Frame& frame, bool accumulate) const;

ATV_INST_MEAN_FIELD(RHF)
ATV_INST_MEAN_FIELD(ROHF)
ATV_INST_MEAN_FIELD(UHF)
ATV_INST_MEAN_FIELD(GHF)
ATV_INST_MEAN_FIELD(RKS)
ATV_INST_MEAN_FIELD(UKS)
ATV_INST_MEAN_FIELD(ROKS)

#undef ATV_INST_MEAN_FIELD

} // namespace ATV::cpu::scf
