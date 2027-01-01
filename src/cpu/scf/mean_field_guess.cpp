/// @file src/cpu/scf/mean_field_guess.cpp
/// @brief Starting densities and reference orbitals of `MeanFieldMethod<D>`.

#include "atomiverse/cpu/scf/methods.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/electronic/aspc_predictor.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/scf/internal/hueckel_guess.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/minao.h"
#include "atomiverse/cpu/scf/internal/orbital_canonicalization.h"
#include "atomiverse/cpu/scf/internal/sap_guess.h"
#include "atomiverse/cpu/scf/scf_guess.h"

namespace ATV::cpu::scf
{

namespace
{
// The symmetric part of a supplied density, which must fit the n functions of this calculation.
RealMatrix supplied_density(const xt::xtensor<double, 2>& p, bool set, int n, const char* name)
{
    if (!set)
        throw std::invalid_argument(std::string("MeanFieldMethod: the initial guess has no ") + name);
    if (static_cast<int>(p.shape(0)) != n || static_cast<int>(p.shape(1)) != n)
    {
        throw std::invalid_argument(std::string("MeanFieldMethod: the initial guess ") + name + " is " +
                                    std::to_string(p.shape(0)) + " x " + std::to_string(p.shape(1)) +
                                    ", this calculation needs " + std::to_string(n) + " x " + std::to_string(n));
    }
    return 0.5 * (p + xt::transpose(p));
}

// A guess without any density asks for the configured cold start.
bool has_density(const SCFInitialGuess* guess) { return guess != nullptr && (guess->has_alpha || guess->has_beta); }
} // namespace

template <typename D>
const SCFInitialGuess* MeanFieldMethod<D>::resolve_guess_(const SCFInitialGuess* guess, const DriveOpts& opts,
                                                          SCFInitialGuess& storage, bool& predicted) const
{
    //   1. the caller's explicit guess   — a caller who hands calc_energy() a density
    //      has a reason (a chosen SCF branch, a continuous finite-difference
    //      path), so no internal warm state may silently displace it;
    //   2. the XL-BOMD auxiliary density — a dynamical variable on the nuclear
    //      clock, available once its history is seeded;
    //   3. the ASPC extrapolation        — a polynomial through the recorded
    //      densities, available once its history is long enough;
    //   4. the previous run's converged density (plain warm start).
    //
    // A prediction that loses is also not *corrected*: `predicted` stays false,
    // so rung 1 takes the same plain full solve a cold method would take.
    // Rungs 2-3 belong to the nuclear clock (`apply_aspc`); rung 4 is shared
    // by line-search trials and committed solves (`warm_start`).
    predicted = false;
    if (guess)
        return guess;
    storage.has_alpha = true;
    storage.has_beta = true;

    // Restricted / GHF carry one channel (the factor-2 total, resp. spinor,
    // density); UHF/UKS/ROHF/ROKS carry α and β.
    if (opts.apply_aspc && xl_alpha_ && xl_alpha_->ready())
    {
        storage.P_alpha = xl_alpha_->aux();
        storage.P_beta = (xl_beta_ && xl_beta_->ready()) ? xl_beta_->aux() : xl_alpha_->aux();
        return &storage;
    }

    // Both channels are polled (predict has no side effect and the pair is
    // used or dropped together).
    if (opts.apply_aspc && use_predictor_ && aspc_alpha_ && aspc_beta_)
    {
        const bool have_alpha = aspc_alpha_->predict(storage.P_alpha);
        const bool have_beta = aspc_beta_->predict(storage.P_beta);
        if (have_alpha && have_beta)
        {
            predicted = true;
            return &storage;
        }
    }

    if (opts.warm_start && has_last_density_)
    {
        storage.P_alpha = last_P_alpha_;
        storage.P_beta = last_P_beta_;
        return &storage;
    }
    return nullptr;
}

template <typename D>
RealMatrix MeanFieldMethod<D>::orthogonalizer_(const RealMatrix& S, int* dropped) const
{
    if (!(lindep_threshold_ > 0))
        return linalg::build_orthogonalization_matrix(S);
    linalg::CanonicalOrth ortho(S, lindep_threshold_);
    if (dropped)
        *dropped = ortho.n_dropped;
    return (ortho.n_dropped > 0) ? std::move(ortho.X) : std::move(ortho.lowdin);
}

template <typename D>
std::pair<RealVector, RealMatrix> MeanFieldMethod<D>::diagonalize_(const RealMatrix& F) const
{
    if constexpr (std::is_same_v<D, RHF>)
    {
        if (auto& symmetry = static_cast<const D*>(this)->symmetry_)
        {
            std::pair<RealVector, RealMatrix> result;
            symmetry->solve(F, result.first, result.second);
            return result;
        }
    }
    const internal::EigenSolver eigen;
    return (n_dropped_ > 0) ? eigen.step_orthogonal(F, X_) : eigen.step(F, S_);
}

template <typename D>
void MeanFieldMethod<D>::seed_spinor_density_(const internal::IntegralView& ints, const SCFInitialGuess* guess)
{
    // GHF initial guess: the noncollinear-magnetism standard "charge
    // density + per-site moment directions" construction (the shape of
    // a plane-wave code's MAGMOM/SAXIS guess). The spin-scalar charge
    // half of an n-dimensional aufbau reference is embedded unrotated
    // (½P_c⊗1₂ — rotating charge would leak spurious spin-off-diagonal
    // weight), and each AO μ is decorated with a full-strength local
    // moment of magnitude d_μ = clamp(P_c(μ,μ), 0, 2−P_c(μ,μ)) pointing
    // along (sin θ_μ, 0, cos θ_μ) in the real-algebra x-z spin plane,
    // θ_μ = guess_spin_rotation·μ. θ = 0 keeps the guess collinear —
    // DIIS then converges onto a collinear UHF stationary point (a
    // saddle on spin-frustrated systems); this trap is test-pinned.
    const int n = ints.n_basis;
    const int N = n_alpha_; // resolve_occupation put the total N here
    const int n_a = (N + 1) / 2;
    const int n_b = N / 2;
    RealMatrix P0;
    if (has_density(guess))
    {
        P0 = supplied_density(guess->P_alpha, guess->has_alpha, 2 * n, "P_alpha");
    }
    else
    {
        // n-dim aufbau charge density (own n-dim orthogonalization —
        // the member X_ is spinor).
        const RealMatrix Xn = orthogonalizer_(ints.S, nullptr);
        auto [eig_n, C_n] = internal::EigenSolver{}.step_orthogonal(ints_Hcore_, Xn);
        (void)eig_n;
        const internal::DensityBuilder density;
        const RealMatrix P_c = density.step(C_n, n_a, n) + density.step(C_n, n_b, n);
        P0 = xt::zeros<double>({2 * n, 2 * n});
        xt::view(P0, xt::range(0, n), xt::range(0, n)) = 0.5 * P_c;
        xt::view(P0, xt::range(n, 2 * n), xt::range(n, 2 * n)) = 0.5 * P_c;

        double theta = 0.0;
        if constexpr (std::is_same_v<D, GHF>)
            theta = static_cast<D*>(this)->guess_spin_rotation();
        for (int mu = 0; mu < n; ++mu)
        {
            const double d = std::min(std::max(P_c(mu, mu), 0.0), 2.0 - P_c(mu, mu));
            const double th = theta * mu;
            const double mz = 0.5 * d * std::cos(th);
            const double mx = 0.5 * d * std::sin(th);
            P0(mu, mu) += mz;
            P0(n + mu, n + mu) -= mz;
            P0(mu, n + mu) += mx;
            P0(n + mu, mu) += mx;
        }
    }
    P_alpha_ = std::move(P0);
    P_beta_ = P_alpha_;
    // Placeholders only: the diagonalize stage overwrites C/ε before the
    // density stage ever reads them (fock → mix → diagonalize → density).
    C_alpha_ = xt::zeros<double>({2 * n, 2 * n});
    C_beta_ = C_alpha_;
    eig_alpha_ = xt::zeros<double>({2 * n});
    eig_beta_ = eig_alpha_;
}

template <typename D>
void MeanFieldMethod<D>::seed_density_(const internal::IntegralView& ints, const SCFInitialGuess* guess, bool seed_only)
{
    const int n = ints.n_basis;
    const int n_alpha = n_alpha_;
    const int n_beta = n_beta_;
    const internal::DensityBuilder density;
    RealMatrix P_alpha;
    RealMatrix P_beta;
    const bool supplied = has_density(guess);
    // The orbitals beside a supplied density are those of the core Hamiltonian.
    InitGuess kind = supplied ? InitGuess::Hcore : init_guess_;
    if (kind == InitGuess::Auto || kind == InitGuess::MINAO)
    {
        const bool allow_spherical = (!is_hf_ || std::is_same_v<D, RHF> || std::is_same_v<D, UHF>) && n_dropped_ == 0;
        const std::string obstacle = minao_obstacle(ints, allow_spherical);
        if (kind == InitGuess::MINAO && !obstacle.empty())
        {
            throw std::invalid_argument("MeanFieldMethod: InitGuess::MINAO cannot start this calculation: " + obstacle +
                                        ". Use InitGuess::Hcore, or InitGuess::Auto to choose per system.");
        }
        kind = obstacle.empty() ? InitGuess::MINAO : InitGuess::Hcore;
    }
    const bool want_minao = kind == InitGuess::MINAO;
    RealMatrix P_minao;
    if (want_minao)
        P_minao = build_minao_density(ints);

    RealVector eig0;
    RealMatrix C0;

    // Hückel / SAP: diagonalize a guess Fock instead of Hcore, then flow
    // through the same orbital-based density branches below (open shell
    // keeps the existing split + HOMO-LUMO mixing rule — both guesses are
    // spin-symmetric; see the guess headers for the averaging limitation).
    const bool want_hueckel = kind == InitGuess::Hueckel;
    const bool want_sap = kind == InitGuess::SAP;
    if ((want_hueckel || want_sap) && ints.has_ecp)
    {
        throw std::runtime_error("MeanFieldMethod::calc_energy: the Hueckel/SAP initial guesses "
                                 "are not "
                                 "available with an ECP (the pack stores valence-reduced Z, so "
                                 "the atomic tables would resolve the wrong element). Use "
                                 "InitGuess::MINAO or InitGuess::Hcore.");
    }
    if ((want_hueckel || want_sap) && !ghost_atoms_.empty())
        throw std::invalid_argument("Hueckel/SAP initial guesses require real centers. Use Hcore for ghost atoms.");
    if (want_hueckel)
    {
        internal::HueckelGuess hueckel(ints.shells, ints.S, ints.atoms);
        std::tie(eig0, C0) = diagonalize_(hueckel.F);
    }
    else if (want_sap)
    {
        const MolecularGrid sap_grid(ints.atoms.data(), static_cast<int>(ints.atoms.size()), grid_level_, n_radial_,
                                     n_angular_);
        internal::SapGuess sap(ints.shells, ints.T, ints.atoms, sap_grid, ints.c2s);
        std::tie(eig0, C0) = diagonalize_(sap.F);
    }
    else if (!seed_only || !want_minao)
    {
        // A projected density needs no Hcore orbitals for inspection.
        std::tie(eig0, C0) = diagonalize_(Hcore_);
    }

    if (supplied)
    {
        P_alpha = supplied_density(guess->P_alpha, guess->has_alpha, n, "P_alpha");
        P_beta = restricted_ ? P_alpha : supplied_density(guess->P_beta, guess->has_beta, n, "P_beta");
    }
    else if (want_minao && restricted_)
    {
        P_alpha = std::move(P_minao);
        if (!seed_only)
            P_beta = P_alpha;
    }
    else if (want_minao)
    {
        // The guess does not break the spin symmetry.
        P_alpha = 0.5 * P_minao;
        P_beta = 0.5 * P_minao;
    }
    else if (restricted_)
    {
        P_alpha = density.step(C0, n_alpha, n, static_cast<double>(2));
        P_beta = P_alpha;
    }
    else
    {
        // An arbitrary rotation at a partially occupied degeneracy seeds a
        // different charge on the finite angular grid. Fix the initial axes
        // before splitting the spin projectors, leaving later Focks unconstrained.
        // The XC grid needs the same orientation in vacuum and at unit dielectric.
        if ((pcm_ || std::is_same_v<D, UKS>) && n_alpha != n_beta)
        {
            internal::orient_degenerate(eig0, C0);
        }
        RealMatrix C_alpha_init = C0;
        // See the MINAO branch: ROHF skips the UHF symmetry-breaking guess.
        // Different spin occupations already give a polarized Hcore density.
        const bool polarized_hcore = is_hf_ && n_alpha != n_beta && kind == InitGuess::Hcore;
        const bool skip_mixing = (!is_hf_ && n_alpha == n_beta) || spin_ == SpinType::RestrictedOpen || polarized_hcore;
        if (n_alpha > 0 && n_beta > 0 && !skip_mixing && n_alpha < static_cast<int>(C0.shape(1)))
            apply_homo_lumo_mixing(C_alpha_init, n_alpha, n);
        P_alpha = density.step(C_alpha_init, n_alpha, n);
        P_beta = density.step(C0, n_beta, n);
    }

    // A spin channel with no occupied orbitals has zero physical density,
    // including at the first Fock build from MINAO or a caller guess.
    if (!restricted_ && n_alpha == 0)
        P_alpha.fill(0.0);
    if (!restricted_ && n_beta == 0)
        P_beta.fill(0.0);
    P_alpha_ = std::move(P_alpha);
    P_beta_ = std::move(P_beta);
    C_alpha_ = C0;
    C_beta_ = C0;
    eig_alpha_ = eig0;
    eig_beta_ = eig0;
}

namespace internal
{

RealMatrix gather_occupied_columns(const SlaterDeterminant& det, SlaterDeterminant::Spin spin)
{
    const RealMatrix& C = det.coefficients(spin);
    const RealVector& f = det.occupations(spin);
    const int n = static_cast<int>(C.shape()[0]);
    const int n_mo = static_cast<int>(C.shape()[1]);
    int n_occ = 0;
    for (int i = 0; i < n_mo; ++i)
    {
        if (f(i) > 0.5)
            ++n_occ;
    }
    if (n_occ == 0 && spin == SlaterDeterminant::Spin::alpha)
    {
        throw std::invalid_argument("MeanFieldMethod::set_mom: spin channel has no occupied "
                                    "orbitals (f_i > 0.5)");
    }
    RealMatrix C_occ = xt::zeros<double>({n, n_occ});
    int col = 0;
    for (int i = 0; i < n_mo; ++i)
    {
        if (f(i) <= 0.5)
            continue;
        xt::view(C_occ, xt::all(), col) = xt::view(C, xt::all(), i);
        ++col;
    }
    return C_occ;
}

} // namespace internal

// ── MOM/IMOM reference install ───────────────────────────────────────────────

template <typename D>
void MeanFieldMethod<D>::store_mom_reference_(const SlaterDeterminant& det)
{
    using Spin = SlaterDeterminant::Spin;
    if (det.generalized())
    {
        throw std::invalid_argument("MeanFieldMethod::set_mom_reference: "
                                    "generalized (GHF) determinants "
                                    "are not supported for MOM/IMOM in this "
                                    "link — use RHF/UHF/RKS/UKS");
    }
    mom_ref_C_alpha_ = internal::gather_occupied_columns(det, Spin::alpha);
    if (det.restricted())
    {
        mom_ref_C_beta_ = mom_ref_C_alpha_;
    }
    else
    {
        mom_ref_C_beta_ = internal::gather_occupied_columns(det, Spin::beta);
    }
}

#define ATV_INST_MEAN_FIELD(T)                                                                                         \
    template const SCFInitialGuess* MeanFieldMethod<T>::resolve_guess_(                                                \
        const SCFInitialGuess* guess, const DriveOpts& opts, SCFInitialGuess& storage, bool& predicted) const;         \
    template RealMatrix MeanFieldMethod<T>::orthogonalizer_(const RealMatrix& S, int* dropped) const;                  \
    template std::pair<RealVector, RealMatrix> MeanFieldMethod<T>::diagonalize_(const RealMatrix& F) const;            \
    template void MeanFieldMethod<T>::seed_spinor_density_(const internal::IntegralView& ints,                         \
                                                           const SCFInitialGuess* guess);                              \
    template void MeanFieldMethod<T>::seed_density_(const internal::IntegralView& ints, const SCFInitialGuess* guess,  \
                                                    bool seed_only);                                                   \
    template void MeanFieldMethod<T>::store_mom_reference_(const SlaterDeterminant& det);

ATV_INST_MEAN_FIELD(RHF)
ATV_INST_MEAN_FIELD(ROHF)
ATV_INST_MEAN_FIELD(UHF)
ATV_INST_MEAN_FIELD(GHF)
ATV_INST_MEAN_FIELD(RKS)
ATV_INST_MEAN_FIELD(UKS)
ATV_INST_MEAN_FIELD(ROKS)

#undef ATV_INST_MEAN_FIELD

} // namespace ATV::cpu::scf
