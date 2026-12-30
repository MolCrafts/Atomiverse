/// @file src/cpu/scf/mean_field_settings.cpp
/// @brief Settings of `MeanFieldMethod<D>`: checks, storage and copies.

#include "atomiverse/cpu/scf/methods.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <omp.h>

#include "atomiverse/cpu/electronic/aspc_predictor.h"
#include "atomiverse/cpu/scf/dftd4.h"
#include "atomiverse/cpu/scf/ecp_potential.h"
#include "atomiverse/cpu/scf/internal/becke_grid.h"

namespace ATV::cpu::scf
{

namespace
{

[[noreturn]] void refuse(const char* setter, const char* rule)
{
    throw std::invalid_argument(std::string("MeanFieldMethod::") + setter + ": " + rule);
}

} // namespace

template <typename D>
void MeanFieldMethod<D>::set_threads(int n)
{
    if (n < 1)
        return;
    requested_threads_ = n;
    cpu::Driver<ATV::scf::Phase>::set_threads(n);
    if (n > 0)
        omp_set_num_threads(n);
}

template <typename D>
void MeanFieldMethod<D>::set_electrons_(const char* method, int n_alpha, int n_beta, bool excess_alpha)
{
    if (n_alpha < 0 || n_beta < 0 || (excess_alpha && n_alpha < n_beta))
    {
        throw std::invalid_argument(std::string(method) + ": n_alpha (" + std::to_string(n_alpha) + ") and n_beta (" +
                                    std::to_string(n_beta) + ") must be nonnegative" +
                                    (excess_alpha ? ", with the unpaired electrons in alpha (n_alpha >= n_beta)" : ""));
    }
    n_alpha_ = n_alpha;
    n_beta_ = n_beta;
}

template <typename D>
void MeanFieldMethod<D>::set_ghost_atoms(std::vector<int> indices)
{
    if (std::ranges::any_of(indices, [](int i) { return i < 0; }))
        refuse("set_ghost_atoms", "atom indices must be nonnegative");
    if (ghost_atoms_ != indices)
        invalidate_open_shell_reference_();
    ghost_atoms_ = std::move(indices);
}

template <typename D>
void MeanFieldMethod<D>::set_ecp(std::string family)
{
    if (!family.empty())
        EcpPotential::family_table(family); // throws for an unknown name
    if (ecp_ != family)
        invalidate_open_shell_reference_();
    ecp_ = std::move(family);
}

template <typename D>
void MeanFieldMethod<D>::set_point_charges(std::vector<cpu::EmbeddingSite> sites, bool self_energy)
{
    if (!std::ranges::all_of(sites, [](const cpu::EmbeddingSite& s) {
            return std::isfinite(s.x) && std::isfinite(s.y) && std::isfinite(s.z) && std::isfinite(s.q);
        }))
        refuse("set_point_charges", "positions and charges must be finite");
    if (!sites.empty() || !point_charges_.empty())
        invalidate_open_shell_reference_();
    point_charges_ = std::move(sites);
    embed_self_energy_ = self_energy;
}

template <typename D>
void MeanFieldMethod<D>::set_external_field(const std::array<double, 3>& field)
{
    if (!std::ranges::all_of(field, [](double f) { return std::isfinite(f); }))
        refuse("set_external_field", "components must be finite");
    if (external_field_ != field)
        invalidate_open_shell_reference_();
    external_field_ = field;
}

template <typename D>
void MeanFieldMethod<D>::set_dispersion(std::optional<D4> dispersion)
{
    if (dispersion && dispersion->charge() != charge())
        refuse("set_dispersion", "use D4.set_charge to match the molecular charge");
    dispersion_ = dispersion;
    *has_result_sp_ = false;
}

template <typename D>
void MeanFieldMethod<D>::set_exact_exchange(std::optional<double> fraction)
{
    if (fraction && (!(*fraction >= 0) || !std::isfinite(*fraction)))
        refuse("set_exact_exchange", "fraction must be finite and >= 0");
    if (exact_exchange_ == fraction)
        return;
    *has_result_sp_ = false;
    set_(exact_exchange_, fraction);
}

template <typename D>
void MeanFieldMethod<D>::set_vv10(bool enabled)
{
    if (enabled && (method_ != MeanFieldType::KS || xc_type_ != xc::XCType::WB97M))
        refuse("set_vv10", "the nonlocal correlation belongs to RKS and UKS with the WB97M functional");
    vv10_ = enabled;
}

template <typename D>
void MeanFieldMethod<D>::set_convergence(double tol, std::optional<double> residual)
{
    if (!(tol > 0) || !std::isfinite(tol))
        refuse("set_convergence", "tol must be finite and > 0 [Hartree]");
    if (residual && (!(*residual > 0) || !std::isfinite(*residual)))
        refuse("set_convergence", "residual must be finite and > 0");
    tol_ = tol;
    residual_ = residual;
}

template <typename D>
void MeanFieldMethod<D>::set_max_iter(int n)
{
    if (n < 1)
        refuse("set_max_iter", "the cap must be at least 1");
    max_iter_ = n;
}

template <typename D>
void MeanFieldMethod<D>::set_diis(int history, int start)
{
    if (history < 0 || start < 0)
        refuse("set_diis", "history and start must be >= 0");
    diis_history_ = history;
    diis_start_ = start;
}

template <typename D>
void MeanFieldMethod<D>::set_mixer(MixerKind kind, double switch_tol)
{
    if (!(switch_tol >= 0) || !std::isfinite(switch_tol))
        refuse("set_mixer", "switch_tol must be finite and >= 0");
    set_(mixer_, kind);
    set_(mixer_switch_tol_, switch_tol);
}

template <typename D>
void MeanFieldMethod<D>::set_damping(double fraction)
{
    if (!(fraction >= 0 && fraction < 1))
        refuse("set_damping", "fraction must be in [0, 1)");
    set_(damping_, fraction);
}

template <typename D>
void MeanFieldMethod<D>::set_level_shift(double shift)
{
    if (!std::isfinite(shift))
        refuse("set_level_shift", "shift must be finite [Hartree]");
    set_(level_shift_, shift);
}

template <typename D>
void MeanFieldMethod<D>::set_linear_dependency_threshold(double threshold)
{
    if (!std::isfinite(threshold))
        refuse("set_linear_dependency_threshold", "threshold must be finite");
    if (lindep_threshold_ != threshold)
        invalidate_open_shell_reference_();
    lindep_threshold_ = threshold;
}

template <typename D>
void MeanFieldMethod<D>::set_soscf(bool enabled, double start, int max_micro, double trust)
{
    if (!std::isfinite(start))
        refuse("set_soscf", "start must be finite");
    if (max_micro < 1)
        refuse("set_soscf", "max_micro must be at least 1");
    if (!(trust > 0) || !std::isfinite(trust))
        refuse("set_soscf", "trust must be finite and > 0");
    set_(soscf_, enabled);
    set_(soscf_start_, start);
    set_(soscf_max_micro_, max_micro);
    set_(soscf_trust_, trust);
}

template <typename D>
void MeanFieldMethod<D>::set_mom(MomStyle style, const SlaterDeterminant& reference)
{
    if (style == MomStyle::Off)
        refuse("set_mom", "style must be MOM or IMOM; clear_mom() returns to the Aufbau filling");
    store_mom_reference_(reference);
    invalidate_open_shell_reference_();
    mom_ = style;
}

template <typename D>
void MeanFieldMethod<D>::clear_mom()
{
    if (mom_ != MomStyle::Off)
        invalidate_open_shell_reference_();
    mom_ = MomStyle::Off;
    mom_ref_C_alpha_ = RealMatrix{};
    mom_ref_C_beta_ = RealMatrix{};
}

template <typename D>
void MeanFieldMethod<D>::set_density_fitting(RI mode, AuxBasis aux_basis)
{
    if (ri_ != mode || aux_basis_ != aux_basis)
        invalidate_open_shell_reference_();
    set_(ri_, mode);
    set_(aux_basis_, aux_basis);
}

template <typename D>
void MeanFieldMethod<D>::set_coulomb(Coulomb kind, int cfmm_order, double cfmm_threshold)
{
    if (cfmm_order < 0)
        refuse("set_coulomb", "cfmm_order must be >= 0");
    if (!(cfmm_threshold > 0 && cfmm_threshold < 1))
        refuse("set_coulomb", "cfmm_threshold must be in (0, 1)");
    if (coulomb_ != kind || cfmm_order_ != cfmm_order || cfmm_threshold_ != cfmm_threshold)
        invalidate_open_shell_reference_();
    set_(coulomb_, kind);
    set_(cfmm_order_, cfmm_order);
    set_(cfmm_threshold_, cfmm_threshold);
}

template <typename D>
void MeanFieldMethod<D>::set_grid(GridLevel level)
{
    if (grid_level_ == level)
        return;
    *has_result_sp_ = false;
    set_(grid_level_, level);
}

template <typename D>
void MeanFieldMethod<D>::set_grid(int n_radial, int n_angular)
{
    if (n_radial < 1 || n_angular < 1)
        refuse("set_grid", "n_radial and n_angular must be at least 1");
    internal::lebedev_grid(n_angular);
    if (grid_level_ == GridLevel::SG0 && n_radial_ == n_radial && n_angular_ == n_angular)
        return;
    *has_result_sp_ = false;
    set_(grid_level_, GridLevel::SG0);
    set_(n_radial_, n_radial);
    set_(n_angular_, n_angular);
}

template <typename D>
void MeanFieldMethod<D>::set_max_memory_mb(double megabytes)
{
    if (!(megabytes >= 0) || !std::isfinite(megabytes))
        refuse("set_max_memory_mb", "the budget must be finite and >= 0 [MB]");
    max_memory_mb_ = megabytes;
}

template <typename D>
void MeanFieldMethod<D>::copy_settings_(const MeanFieldMethod& other)
{
    ghost_atoms_ = other.ghost_atoms_;
    ecp_ = other.ecp_;
    x2c_ = other.x2c_;
    point_charges_ = other.point_charges_;
    embed_self_energy_ = other.embed_self_energy_;
    external_field_ = other.external_field_;
    dispersion_ = other.dispersion_;
    exact_exchange_ = other.exact_exchange_;
    vv10_ = other.vv10_;
    tol_ = other.tol_;
    residual_ = other.residual_;
    max_iter_ = other.max_iter_;
    diis_history_ = other.diis_history_;
    diis_start_ = other.diis_start_;
    mixer_ = other.mixer_;
    mixer_switch_tol_ = other.mixer_switch_tol_;
    damping_ = other.damping_;
    level_shift_ = other.level_shift_;
    lindep_threshold_ = other.lindep_threshold_;
    soscf_ = other.soscf_;
    soscf_start_ = other.soscf_start_;
    soscf_max_micro_ = other.soscf_max_micro_;
    soscf_trust_ = other.soscf_trust_;
    init_guess_ = other.init_guess_;
    ri_ = other.ri_;
    aux_basis_ = other.aux_basis_;
    coulomb_ = other.coulomb_;
    cfmm_order_ = other.cfmm_order_;
    cfmm_threshold_ = other.cfmm_threshold_;
    grid_level_ = other.grid_level_;
    n_radial_ = other.n_radial_;
    n_angular_ = other.n_angular_;
    max_memory_mb_ = other.max_memory_mb_;
    mpi_ = other.mpi_;
    compute_force_ = other.compute_force_;
    requested_threads_ = other.requested_threads_;
    if constexpr (std::is_same_v<D, RHF>)
    {
        auto& self = static_cast<RHF&>(*this);
        const auto& source = static_cast<const RHF&>(other);
        if (auto group = source.symmetry_group())
        {
            self.set_symmetry(*group, source.irrep_electrons());
        }
        else if (self.symmetry_group())
        {
            self.clear_symmetry();
        }
        self.set_periodic(source.periodic());
        self.set_convergence(other.tol_, other.residual_, source.density_tol());
    }
    stages_stale_ = true;
}

template <typename D>
void MeanFieldMethod<D>::set_predictor(int order, int corrector_steps, double corrector_tol, bool fallback)
{
    if (corrector_steps < 1)
        throw std::invalid_argument("MeanFieldMethod::set_predictor: corrector_steps must be at least 1");
    if (!(corrector_tol > 0) || !std::isfinite(corrector_tol))
        throw std::invalid_argument("MeanFieldMethod::set_predictor: corrector_tol must be finite and > 0");
    use_predictor_ = true;
    corrector_steps_ = corrector_steps;
    corrector_tol_ = corrector_tol;
    fallback_full_scf_ = fallback;
    aspc_alpha_ = std::make_unique<electronic::ASPCPredictor>(order);
    aspc_beta_ = std::make_unique<electronic::ASPCPredictor>(order);
}

#define ATV_INST_MEAN_FIELD(T)                                                                                         \
    template void MeanFieldMethod<T>::set_threads(int n);                                                              \
    template void MeanFieldMethod<T>::set_electrons_(const char* method, int n_alpha, int n_beta, bool excess_alpha);  \
    template void MeanFieldMethod<T>::set_ghost_atoms(std::vector<int> indices);                                       \
    template void MeanFieldMethod<T>::set_ecp(std::string family);                                                     \
    template void MeanFieldMethod<T>::set_point_charges(std::vector<cpu::EmbeddingSite> sites, bool self_energy);      \
    template void MeanFieldMethod<T>::set_external_field(const std::array<double, 3>& field);                          \
    template void MeanFieldMethod<T>::set_dispersion(std::optional<D4> dispersion);                                    \
    template void MeanFieldMethod<T>::set_exact_exchange(std::optional<double> fraction);                              \
    template void MeanFieldMethod<T>::set_vv10(bool enabled);                                                          \
    template void MeanFieldMethod<T>::set_convergence(double tol, std::optional<double> residual);                     \
    template void MeanFieldMethod<T>::set_max_iter(int n);                                                             \
    template void MeanFieldMethod<T>::set_diis(int history, int start);                                                \
    template void MeanFieldMethod<T>::set_mixer(MixerKind kind, double switch_tol);                                    \
    template void MeanFieldMethod<T>::set_damping(double fraction);                                                    \
    template void MeanFieldMethod<T>::set_level_shift(double shift);                                                   \
    template void MeanFieldMethod<T>::set_linear_dependency_threshold(double threshold);                               \
    template void MeanFieldMethod<T>::set_soscf(bool enabled, double start, int max_micro, double trust);              \
    template void MeanFieldMethod<T>::set_mom(MomStyle style, const SlaterDeterminant& reference);                     \
    template void MeanFieldMethod<T>::clear_mom();                                                                     \
    template void MeanFieldMethod<T>::set_density_fitting(RI mode, AuxBasis aux_basis);                                \
    template void MeanFieldMethod<T>::set_coulomb(Coulomb kind, int cfmm_order, double cfmm_threshold);                \
    template void MeanFieldMethod<T>::set_grid(GridLevel level);                                                       \
    template void MeanFieldMethod<T>::set_grid(int n_radial, int n_angular);                                           \
    template void MeanFieldMethod<T>::set_max_memory_mb(double megabytes);                                             \
    template void MeanFieldMethod<T>::copy_settings_(const MeanFieldMethod& other);                                    \
    template void MeanFieldMethod<T>::set_predictor(int order, int corrector_steps, double corrector_tol,              \
                                                    bool fallback);

ATV_INST_MEAN_FIELD(RHF)
ATV_INST_MEAN_FIELD(ROHF)
ATV_INST_MEAN_FIELD(UHF)
ATV_INST_MEAN_FIELD(GHF)
ATV_INST_MEAN_FIELD(RKS)
ATV_INST_MEAN_FIELD(UKS)
ATV_INST_MEAN_FIELD(ROKS)

#undef ATV_INST_MEAN_FIELD

} // namespace ATV::cpu::scf
