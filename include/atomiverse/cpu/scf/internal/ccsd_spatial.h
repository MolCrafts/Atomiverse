/// @file cpu/scf/internal/ccsd_spatial.h
/// @brief Closed-shell spatial-orbital CCSD, one amplitude iteration.
///
/// The product loops are `cpu::scf::CCSD` and `cpu::scf::CC2`
/// (`Driver<cc::Phase>`). This type is the engine those loops call: `update` is
/// one step of the spatial amplitude equations (Hirata et al., J. Chem. Phys.
/// 120, 2581 (2004)). `cc2` selects the CC2 doubles residual (Christiansen,
/// Koch & Jørgensen, Chem. Phys. Lett. 243, 409 (1995)); the singles residual
/// stays full CCSD. `mix` accepts the amplitudes, with DIIS extrapolation when
/// it is on, and `energy` evaluates the correlation energy. Nothing here sets a
/// converged flag.
///
/// Reference: Scuseria, Janssen, Schaefer, J. Chem. Phys. 89, 7382 (1988);
/// Hirata et al., J. Chem. Phys. 120, 2581 (2004).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/scf/internal/cc_diis.h"
#include "atomiverse/cpu/scf/internal/cc_pair_domains.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV::cpu::scf
{

namespace internal
{
struct TriplesResponse;
}

/// @brief One closed-shell spatial CCSD amplitude state.
///
/// Construction builds denominators, the MP2 T₂ guess, and the DIIS
/// buffers. Each later call is one amplitude stage. This type does not
/// decide convergence.
struct CcsdSpatialCycle
{
    /// @brief Denominators, MP2 T₂ guess, and DIIS buffers.
    /// @param ints Integral pack with the dense ERI tensor materialized.
    /// @param det Converged closed-shell RHF determinant.
    /// @param e_scf_ha SCF total energy [Hartree].
    /// @param diis_history Vectors that `mix` extrapolates from. 0 copies the
    ///        Jacobi amplitudes (same fixed point).
    /// @param frozen Number of lowest occupied orbitals excluded from correlation.
    /// @param pno_threshold Optional pair occupation cutoff for CCSD.
    /// @param cc2_on When true, the doubles residual is `rccsd.update_amps`
    ///        with `cc.cc2`. When false, the residual is full CCSD.
    /// @throws std::invalid_argument on open-shell / missing ERI / non-aufbau
    ///         denominators (no silent fallback). No virtuals is a trivial
    ///         zero-correlation state.
    CcsdSpatialCycle(const internal::IntegralView& ints, const SlaterDeterminant& det, double e_scf_ha,
                     int diis_history, bool cc2_on = false, int frozen = 0,
                     std::optional<double> pno_threshold = std::nullopt);

    /// @brief Canonical restricted perturbative triples.
    /// @param response Optional fixed-amplitude derivatives for the Lambda and orbital equations.
    /// @return Energy increment [Hartree].
    [[nodiscard]] double triples(internal::TriplesResponse* response = nullptr) const;

    /// @brief One `rccsd.update_amps` step. Stores the Jacobi increment.
    ///        Doubles follow `if cc.cc2` when `cc2` is set.
    void update();

    /// @brief DIIS extrapolant, or the raw Jacobi amplitudes when DIIS is off.
    void mix();

    /// @brief `rccsd.energy` of the current amplitudes [Hartree]. Caches
    ///        `e_corr`.
    /// @return Correlation energy [Hartree].
    double energy();

    /// @brief max|Δt₁|, max|Δt₂| from the last `update` [dimensionless].
    /// @return Amplitude residual. Zero before the first update.
    [[nodiscard]] double residual() const { return std::max(dt1, dt2); }

    [[nodiscard]] bool has_domains() const { return domains_.has_value(); }
    [[nodiscard]] const std::vector<int>& pno_ranks() const
    {
        if (!domains_)
            throw std::bad_optional_access();
        return domains_->ranks();
    }
    [[nodiscard]] std::optional<std::array<double, 2>> first_residual() const { return first_residual_; }
    [[nodiscard]] std::array<double, 2> projected_residual() const { return projected_residual_; }

    xt::xtensor<double, 4> eri;
    xt::xtensor<double, 2> t1;
    xt::xtensor<double, 4> t2;
    xt::xtensor<double, 2> t1new;
    xt::xtensor<double, 4> t2new;
    xt::xtensor<double, 2> eia;
    xt::xtensor<double, 4> eijab;
    std::optional<internal::CcAmplitudeDiis> diis; ///< Empty for plain Jacobi updates.
    std::vector<double> amp;
    std::vector<double> err;
    int no = 0;
    int nv = 0;
    std::size_t No = 0;
    std::size_t Nv = 0;
    /// @brief SCF total stored at construction [Hartree].
    double e_scf = 0.0;
    /// @brief Correlation energy from the last `energy` [Hartree].
    double e_corr = 0.0;
    double dt1 = 0.0;
    double dt2 = 0.0;
    /// @brief Doubles residual is the CC2 truncation of `update_amps`.
    bool cc2 = false;
    /// @brief True when the reference has no virtual orbitals.
    bool trivial = false;

    // Spin-adapted integrals and scratch of the residuals.
    xt::xtensor<double, 4> direct_exchange_kcd, direct_exchange_kld;
    xt::xtensor<double, 2> occupied_product, virtual_product;
    xt::xtensor<double, 4> pajb, iajb;
    xt::xtensor<double, 3> virtual_panel, occupied_panel;

    std::optional<internal::CcPairDomains> domains_;
    std::optional<std::array<double, 2>> first_residual_;
    std::array<double, 2> projected_residual_{};

    // Fock blocks become Lvv and Loo after the singles contraction.
    xt::xtensor<double, 2> fvv_, foo_, fov_;
    xt::xtensor<double, 4> woooo_, wvvvv_, singles_, a_, b_;
    xt::xtensor<double, 4> w_, v_, ring_, exchange_, t_, x_, dressed_;

  private:
    void allocate_residuals();
    void update_cc2_doubles();
    void update_ccsd_doubles();

    [[nodiscard]] double OO(int i, int j, int k, int l) const { return eri(i, j, k, l); }
    [[nodiscard]] double OVOV(int i, int a, int j, int b) const { return eri(i, no + a, j, no + b); }
    [[nodiscard]] double OOVV(int i, int j, int a, int b) const { return eri(i, j, no + a, no + b); }
    [[nodiscard]] double OVVO(int i, int a, int b, int j) const { return eri(i, no + a, no + b, j); }
    [[nodiscard]] double OVVV(int i, int a, int b, int c) const { return eri(i, no + a, no + b, no + c); }
    [[nodiscard]] double OVOO(int i, int a, int j, int k) const { return eri(i, no + a, j, k); }
    [[nodiscard]] double VVVV(int a, int b, int c, int d) const { return eri(no + a, no + b, no + c, no + d); }
};

} // namespace ATV::cpu::scf
