/// @file src/cpu/scf/mean_field_integrals.cpp
/// @brief Integrals of `MeanFieldMethod<D>`: core Hamiltonian, two-electron tensors, environment, solvent.

#include "atomiverse/cpu/scf/methods.h"

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/scf/ecp_potential.h"
#include "atomiverse/cpu/scf/internal/basis_lookup.h"
#include "atomiverse/cpu/scf/internal/external_field.h"
#include "atomiverse/cpu/scf/internal/hamiltonian_builder.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/level_shift.h"
#include "atomiverse/cpu/scf/internal/minao.h"
#include "atomiverse/cpu/scf/internal/pcm.h"
#include "atomiverse/cpu/scf/internal/periodic_hf.h"
#include "atomiverse/cpu/scf/internal/point_charges.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::scf
{

// @brief Rebuild private integral fields at the current geometry and resolve
// occupation — see the header for why OpenPositions and ghost/x2c guards stay
// with the caller. Fill still uses a transitional temporary storage type.
template <typename D>
void MeanFieldMethod<D>::materialize_eri_()
{
    if (ints_ERI_.size() == 0)
        ints_ERI_ = integral_view_().eri_working();
}

template <typename D>
const RealMatrix& MeanFieldMethod<D>::post_hf_fitted_pairs_() const
{
    return fock_stage_->hamiltonian_.fit().b_tensor();
}

template <typename D>
const internal::ExactJK* MeanFieldMethod<D>::response_exchange_() const
{
    return fock_stage_ ? &fock_stage_->hamiltonian_.attenuated_engine() : nullptr;
}

template <typename D>
const internal::ExactJK* MeanFieldMethod<D>::post_hf_coulomb_cache_() const
{
    if constexpr (std::is_same_v<D, RHF> || std::is_same_v<D, UHF> || std::is_same_v<D, ROHF> ||
                  std::is_same_v<D, RKS> || std::is_same_v<D, UKS> || std::is_same_v<D, GHF>)
    {
        if (ri_ == RI::None && coulomb_ == Coulomb::Direct && fock_stage_ && ints_ERI_.size() == 0)
        {
            const auto& engine = fock_stage_->hamiltonian_.coulomb_engine();
            if (engine.cached())
                return &engine;
        }
    }
    return nullptr;
}

template <typename D>
internal::IntegralView MeanFieldMethod<D>::rebuild_integrals_(const Frame& frame, bool compute_pvp)
{
    // Fill into a temporary, then move into method-owned **fields** (no bag kept).
    internal::IntegralWorkspace fill{frame, basis_,       charge_,     false,
                                     ecp_,  ghost_atoms_, compute_pvp, std::is_same_v<D, UHF>};
    if constexpr (std::is_same_v<D, RHF>)
    {
        if (static_cast<const D*>(this)->periodic())
        {
            if (!frame.box.is_orthorhombic())
                throw std::invalid_argument("a periodic RHF needs an orthorhombic Frame.box");
            if (fill.spherical())
            {
                throw std::invalid_argument("a periodic RHF takes Cartesian bases only (e.g. "
                                            "BasisSet::STO3G)");
            }
            const double L[3] = {
                units::convert(frame.box.length(0), units::Length::Angstrom, units::Length::Bohr),
                units::convert(frame.box.length(1), units::Length::Angstrom, units::Length::Bohr),
                units::convert(frame.box.length(2), units::Length::Angstrom, units::Length::Bohr),
            };
            const auto spec = internal::lattice_spec(L, internal::shell_pair_rcut(fill.shells));
            if (spec.has_extra())
            {
                const auto blocks = blocks_from_shells(fill.shells);
                const auto n = static_cast<std::size_t>(fill.n_basis);
                fill.ERI = xt::zeros<double>({n, n, n, n});
                internal::fill_eri_lattice(blocks, spec, fill.ERI);
                internal::apply_gamma_images(fill, spec);
            }
        }
    }
    ints_S_ = std::move(fill.S);
    ints_T_ = std::move(fill.T);
    ints_V_ = std::move(fill.V);
    ints_Hcore_ = std::move(fill.Hcore);
    ints_W_ = std::move(fill.W);
    ints_ERI_ = std::move(fill.ERI);
    ints_V_nuc_ = fill.V_nuc;
    ints_n_basis_ = fill.n_basis;
    ints_n_basis_cart_ = fill.n_basis_cart;
    ints_n_electrons_ = fill.n_electrons;
    ints_ecp_ = std::move(fill.ecp);
    ints_has_ecp_ = fill.has_ecp;
    ints_ecp_centers_ = std::move(fill.ecp_centers);
    ints_embed_charges_.clear();
    ints_embed_self_energy_ = true;
    ints_external_field_ = {{0.0, 0.0, 0.0}};
    ints_solvent_eps_ = 0.0;
    ints_solvent_radii_scale_ = fill.solvent_radii_scale;
    ints_solvent_x_ = fill.solvent_x;
    ints_solvent_model_ = fill.solvent_model;
    ints_atoms_ = std::move(fill.atoms);
    ints_shell_data_ = std::move(fill.shell_data);
    ints_shell_atom_ = std::move(fill.shell_atom);
    *ints_shells_sp_ = std::move(fill.shells);
    for (std::size_t i = 0; i < ints_shells_sp_->size(); ++i)
    {
        auto& sh = (*ints_shells_sp_)[i];
        const int np = sh.n_prim;
        sh.alpha = ints_shell_data_[i].data();
        sh.coeff = ints_shell_data_[i].data() + np;
    }
    *ints_c2s_sp_ = std::move(fill.c2s);
    resolve_occupation(ints_n_electrons_);
    return integral_view_();
}

template <typename D>
bool MeanFieldMethod<D>::prepare_projection_(const Frame& frame)
{
    // RHF and UHF inspect seeds on fresh methods. A supported MINAO
    // projection consumes only S and the normalized target shells. Keep
    // the full rebuild for Hcore fallback and environment validation.
    if constexpr (std::is_same_v<D, RHF>)
    {
        if (static_cast<const D*>(this)->periodic())
            return false;
    }
    if constexpr (std::is_same_v<D, RHF> || std::is_same_v<D, UHF>)
    {
        if (init_guess_ == InitGuess::MINAO && !x2c_ && ecp_.empty() && internal::default_orbital_ecp(basis_).empty() &&
            point_charges_.empty() && external_field_ == std::array<double, 3>{} && solvent_eps_ == 0)
        {
            AtomList atoms{frame, charge_, ghost_atoms_};
            ShellList shells{atoms, basis_, std::is_same_v<D, UHF>};
            ints_atoms_ = std::move(atoms.atoms);
            if (minao_supported(integral_view_()))
            {
                const bool spherical = angular_convention(basis_) == basis_data::AngularConvention::Spherical;
                ints_n_basis_cart_ = shells.n_basis;
                ints_S_ = internal::IntegralWorkspace::overlap(shells, spherical ? ints_c2s_sp_.get() : nullptr);
                ints_n_basis_ = static_cast<int>(ints_S_.shape(0));
                const int n = ints_n_basis_;
                if (n == 0 || !(ints_S_(0, 0) > lindep_threshold_))
                    return false;
                if (spherical && lindep_threshold_ > 0)
                {
                    // S - tau I positive definite certifies that every mode survives.
                    // Leave a roundoff margin for the normalized metric. At the
                    // boundary, let the full SCF eigensolve decide (including ties).
                    RealMatrix shifted = ints_S_;
                    const double margin = 16 * std::numeric_limits<double>::epsilon() * n * n;
                    for (int i = 0; i < n; ++i)
                        shifted(i, i) -= lindep_threshold_ + margin;
                    int info = 0;
                    dpotrf_("L", &n, shifted.data(), &n, &info);
                    if (info != 0)
                        return false;
                }
                ints_n_electrons_ = atoms.n_electrons;
                ints_shell_data_ = std::move(shells.shell_storage);
                *ints_shells_sp_ = std::move(shells.shells);
                ints_shell_atom_ = std::move(shells.atom_of);
                resolve_occupation(ints_n_electrons_);
                return true;
            }
        }
    }
    return false;
}

template <typename D>
void MeanFieldMethod<D>::refuse_unsupported_(const internal::IntegralView& ints) const
{
    if constexpr (std::is_same_v<D, RHF>)
    {
        const auto& self = static_cast<const D&>(*this);
        if (self.symmetry_ &&
            (self.periodic() || mom_ != MomStyle::Off || soscf_ || ri_ != RI::None || coulomb_ != Coulomb::Direct ||
             !point_charges_.empty() || external_field_ != std::array<double, 3>{} || solvent_eps_ != 0 || x2c_ ||
             ints.has_ecp || dispersion_ || cpmd_ ||
             (init_guess_ != InitGuess::MINAO && init_guess_ != InitGuess::Hcore)))
        {
            throw std::invalid_argument("RHF symmetry requires isolated all-electron exact HF, MINAO or Hcore and no "
                                        "orbital rotations, fields or embedding");
        }
    }
    // SOSCF is HF-only: the CIAH Hessian products carry no XC
    // second-order kernel, so a Kohn-Sham run would silently Newton-step the
    // wrong surface. Refuse.
    if (soscf_ && !is_hf_)
    {
        throw std::invalid_argument("MeanFieldMethod::calc_energy: soscf is supported for HF "
                                    "(RHF/UHF) "
                                    "only — the Kohn-Sham orbital Hessian needs the XC second-order "
                                    "kernel, which this SOSCF link does not include. Disable soscf "
                                    "or run RHF/UHF.");
    }

    // GHF-unsupported knobs — explicit refusal instead of a silently wrong
    // Restricted/Unrestricted branch (no fallback). Analytic forces are
    // supported (spinor W + unsymmetrized four-block exchange); see
    // ScfGradient and accumulate_two_electron_gradient.
    if (spin_ == SpinType::Generalized)
    {
        if (soscf_)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: soscf is not supported for "
                                        "GHF "
                                        "— the CIAH orbital Hessian has no spinor rotation blocks. "
                                        "Disable soscf.");
        }
        if (std::abs(level_shift_) > internal::kLevelShiftSkipThreshold)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: level_shift is not supported "
                                        "for GHF "
                                        "— the restricted shift projector 0.5*P is not the spinor "
                                        "occupied projector. Use set_level_shift(0).");
        }
        if (mixer_ != MixerKind::CDIIS)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: EDIIS/ADIIS mixers are not "
                                        "validated "
                                        "for the GHF spinor loop — use MixerKind::CDIIS.");
        }
        if (use_predictor_)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: the "
                                        "ASPC density predictor is not "
                                        "supported for GHF in this link.");
        }
        if (init_guess_ != InitGuess::Hcore)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: GHF supports InitGuess::Hcore "
                                        "only — "
                                        "the MINAO/Hueckel/SAP guesses are spin-balanced, which "
                                        "makes the collinearity-breaking spin rotation a no-op "
                                        "(silent UHF-saddle trap). Keep the GHF default.");
        }
    }

    // ROHF-unsupported knobs — explicit refusal instead of a silently wrong
    // Restricted/Unrestricted branch (no fallback).
    const bool rohf = (spin_ == SpinType::RestrictedOpen);
    if (rohf)
    {
        if (soscf_)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: soscf is not supported for "
                                        "ROHF "
                                        "— the CIAH orbital Hessian does not include the Roothaan "
                                        "coupling terms. Disable soscf.");
        }
        if (std::abs(level_shift_) > internal::kLevelShiftSkipThreshold)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: level_shift is not supported "
                                        "for ROHF "
                                        "— the restricted shift projector 0.5*P_tot is not the "
                                        "open-shell occupied projector. Use set_level_shift(0).");
        }
    }
    if (mom_ != MomStyle::Off)
    {
        if (spin_ == SpinType::Generalized || rohf)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: mom != Off is not supported for "
                                        "ROHF/"
                                        "GHF in this link — use RHF/UHF/RKS/UKS with set_mom "
                                        "or UHF::delta_scf");
        }
        if (static_cast<int>(mom_ref_C_alpha_.shape()[1]) != n_alpha_ ||
            (!restricted_ && static_cast<int>(mom_ref_C_beta_.shape()[1]) != n_beta_))
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: MOM reference occupation count "
                                        "does "
                                        "not match n_alpha/n_beta (got C_ref_a cols=" +
                                        std::to_string(mom_ref_C_alpha_.shape()[1]) +
                                        ", n_alpha=" + std::to_string(n_alpha_) + ")");
        }
        if (static_cast<int>(mom_ref_C_alpha_.shape()[0]) != ints.n_basis)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: MOM reference AO dimension " +
                                        std::to_string(mom_ref_C_alpha_.shape()[0]) + " != n_basis " +
                                        std::to_string(ints.n_basis));
        }
    }
    const int n_alpha = n_alpha_;
    const int n_beta = n_beta_;

    // Occupation validity guard (no-fallback discipline).
    if (n_alpha < 0 || n_beta < 0 || n_alpha + n_beta != ints.n_electrons || (restricted_ && n_alpha != n_beta))
    {
        throw std::invalid_argument("MeanFieldMethod::calc_energy: inconsistent occupation "
                                    "configuration "
                                    "(n_electrons=" +
                                    std::to_string(ints.n_electrons) + ", n_alpha=" + std::to_string(n_alpha) +
                                    ", n_beta=" + std::to_string(n_beta) +
                                    "): requires n_alpha >= 0, n_beta >= 0, n_alpha + n_beta == "
                                    "n_electrons, and n_alpha == n_beta when Restricted. Check the "
                                    "molecular charge / spin multiplicity.");
    }
}

template <typename D>
void MeanFieldMethod<D>::apply_environment_(const internal::IntegralView& ints)
{
    const bool field_active =
        std::abs(external_field_[0]) > 0.0 || std::abs(external_field_[1]) > 0.0 || std::abs(external_field_[2]) > 0.0;

    // Apply environment to the n-dimensional Hcore / classical energy
    // *before* any GHF spinor embed so both spin blocks share the same
    // one-electron environment (Frame-pure: env is never parked on Frame).
    RealMatrix H = ints.Hcore;
    double v_nuc = ints.V_nuc;
    if (!point_charges_.empty())
    {
        const internal::PointChargeEmbedding emb(point_charges_);
        RealMatrix Venv = emb.core_matrix(ints.shells);
        if (ints.spherical())
        {
            const auto ct = xt::transpose(ints.c2s);
            Venv = xt::linalg::dot(ct, xt::linalg::dot(Venv, ints.c2s));
        }
        H += Venv;
        v_nuc += emb.nuclear_energy(ints.atoms);
        if (embed_self_energy_)
            v_nuc += emb.self_energy();
        // Retain charges + self-energy gate for the analytic gradient.
        ints_embed_charges_ = point_charges_;
        ints_embed_self_energy_ = embed_self_energy_;
    }
    if (field_active)
    {
        const internal::ExternalField field(external_field_, ints.atoms);
        RealMatrix Vf = field.core_matrix(ints.shells);
        if (ints.spherical())
        {
            const auto ct = xt::transpose(ints.c2s);
            Vf = xt::linalg::dot(ct, xt::linalg::dot(Vf, ints.c2s));
        }
        H += Vf;
        v_nuc += field.nuclear_energy(ints.atoms);
        // Retain the field on the pack so the analytic gradient can rebuild
        // dV_field/dR + the nuclear field-energy derivative.
        ints_external_field_ = external_field_;
    }

    // Publish the environment-augmented Hcore back onto the private pack so
    // FockStage / HamiltonianBuilder (which read `integrals.Hcore`, not the
    // method member) build F = H_env + G. Energy uses Hcore_ + v_nuc_ below;
    // if only the member were updated, ½Tr[(H_env+F_vac)P] would undercount
    // the field/embedding by exactly ½.
    ints_Hcore_ = H;
    ints_V_nuc_ = v_nuc;
}

template <typename D>
void MeanFieldMethod<D>::prepare_solvent_(const internal::IntegralView& ints)
{
    // C-PCM: private reaction-field workspace. Rebuilt every run (geometry
    // may have moved). solvent_eps_ == 0 keeps pcm_ null so FockStage is a
    // pure vacuum path. FockStage captures pcm_.get() at wire time, so any
    // rebuild of pcm_ (or a toggle on/off) must re-wire the stages.
    const bool solvent_active = solvent_eps_ > 0.0;
    e_solvent_ = 0;
    e_pcm_fock_half_ = 0;
    const bool had_pcm = (pcm_ != nullptr);
    if (solvent_active)
    {
        if (spin_ == SpinType::Generalized)
        {
            throw std::invalid_argument("MeanFieldMethod::calc_energy: solvent_eps_ > 0 is not "
                                        "supported for "
                                        "GHF in this link — clear solvent_eps_ or use "
                                        "RHF/UHF/RKS/UKS.");
        }
        pcm_ = std::make_unique<internal::Pcm>(ints.atoms, solvent_eps_, solvent_radii_scale_, solvent_x_,
                                               /*lebedev_n=*/302, solvent_model_, frozen_polarization_);
        if (ints.spherical())
        {
            pcm_->prepare(ints.shells, ints.c2s);
        }
        else
        {
            pcm_->prepare(ints.shells);
        }
        // Retain solvent parameters so ScfGradient can rebuild the cavity at
        // displaced geometries for ∂ΔG_el/∂R at fixed density.
        ints_solvent_eps_ = solvent_eps_;
        ints_solvent_radii_scale_ = solvent_radii_scale_;
        ints_solvent_x_ = solvent_x_;
        ints_solvent_model_ = solvent_model_;
    }
    else
    {
        pcm_.reset();
        ints_solvent_eps_ = 0.0;
        ints_solvent_radii_scale_ = solvent_radii_scale_;
        ints_solvent_x_ = solvent_x_;
        ints_solvent_model_ = solvent_model_;
    }
    // Rebind whenever the solvent workspace is present (pointer always new)
    // or when it was dropped after a previous solvent run.
    if (driver_built_ && (solvent_active || had_pcm))
        reset_built_driver_();
}

#define ATV_INST_MEAN_FIELD(T)                                                                                         \
    template void MeanFieldMethod<T>::materialize_eri_();                                                              \
    template const RealMatrix& MeanFieldMethod<T>::post_hf_fitted_pairs_() const;                                      \
    template const internal::ExactJK* MeanFieldMethod<T>::response_exchange_() const;                                  \
    template const internal::ExactJK* MeanFieldMethod<T>::post_hf_coulomb_cache_() const;                              \
    template internal::IntegralView MeanFieldMethod<T>::rebuild_integrals_(const Frame& frame, bool compute_pvp);      \
    template bool MeanFieldMethod<T>::prepare_projection_(const Frame& frame);                                         \
    template void MeanFieldMethod<T>::refuse_unsupported_(const internal::IntegralView& ints) const;                   \
    template void MeanFieldMethod<T>::apply_environment_(const internal::IntegralView& ints);                          \
    template void MeanFieldMethod<T>::prepare_solvent_(const internal::IntegralView& ints);

ATV_INST_MEAN_FIELD(RHF)
ATV_INST_MEAN_FIELD(ROHF)
ATV_INST_MEAN_FIELD(UHF)
ATV_INST_MEAN_FIELD(GHF)
ATV_INST_MEAN_FIELD(RKS)
ATV_INST_MEAN_FIELD(UKS)
ATV_INST_MEAN_FIELD(ROKS)

#undef ATV_INST_MEAN_FIELD

} // namespace ATV::cpu::scf
