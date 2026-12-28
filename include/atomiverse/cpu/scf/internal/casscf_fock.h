/// @file cpu/scf/internal/casscf_fock.h
/// @brief Closed-shell generalized Fock contraction for orbital rotations.
#pragma once

#include <span>
#include <utility>
#include <vector>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf::internal
{

class ExactJK;

/// @brief Elements per packed row for a active orbitals.
constexpr int casscf_row_width(int a) { return a + a * a * a; }

/// @brief Inactive Fock matrix and the two active-pair ERI blocks [Ha].
class CasscfIntegrals
{
  public:
    CasscfIntegrals(const xt::xtensor<double, 4>& ao, int orbitals, int active, const ExactJK* cache = nullptr,
                    std::size_t nao = 0);
    ~CasscfIntegrals() = default;
    CasscfIntegrals(const CasscfIntegrals&) = delete;
    CasscfIntegrals& operator=(const CasscfIntegrals&) = delete;
    /// Refresh the blocks for the current MO coefficients.
    void transform(const xt::xtensor<double, 2>& h, const xt::xtensor<double, 2>& C, int core);
    /// Sum of h_ii over the core orbitals.
    [[nodiscard]] double bare_core_trace() const { return bare_core_trace_; }
    /// Inactive Fock matrix.
    [[nodiscard]] const xt::xtensor<double, 2>& inactive() const { return inactive_; }
    /// (pq|uv)
    [[nodiscard]] const xt::xtensor<double, 4>& coulomb() const { return coulomb_; }
    /// (pu|qv)
    [[nodiscard]] const xt::xtensor<double, 4>& exchange() const { return exchange_; }

  private:
    double bare_core_trace_ = 0;
    xt::xtensor<double, 2> inactive_;
    xt::xtensor<double, 4> coulomb_, exchange_;
    // Dense input rows are borrowed. Cached rows are owned once per unordered pair.
    std::vector<std::vector<double>> rows;
    std::vector<std::vector<std::pair<int, const double*>>> partners;
    xt::xtensor<double, 2> density, potential, projected;
    xt::xtensor<double, 4> j, k, half;
};

/// @brief Contract active densities with MO integrals and a doubly occupied core.
/// @param mo Inactive and active-pair MO blocks [Ha].
/// @param one Spin-summed active one-particle density.
/// @param two Spin-summed active two-particle density.
/// @param core Number of doubly occupied inactive orbitals.
/// @param integrals Scratch with one packed row per MO.
/// @param density Scratch with one packed row per active orbital.
/// @param F Output [Ha] on the diagonal and between different orbital subspaces.
///         Unused within-subspace off-diagonal entries default to zero.
/// @param complete Include occupied off-diagonals for the Pulay term.
void casscf_fock(const CasscfIntegrals& mo, const xt::xtensor<double, 2>& one, const xt::xtensor<double, 4>& two,
                 int core, std::span<double> integrals, std::span<double> density, xt::xtensor<double, 2>& F,
                 bool complete = false);

/// @brief Fixed-CI diagonal orbital Hessian at the starting orbitals.
/// @param mo Inactive and active-pair MO blocks [Ha].
/// @param act1 Spin-summed active one-particle density.
/// @param act2 Spin-summed active two-particle density.
/// @param F Generalized Fock matrix [Ha].
/// @param ncore Number of doubly occupied inactive orbitals.
/// @param curvature Output [Ha] indexed by core and active orbital.
void casscf_core_active_curvature(const CasscfIntegrals& mo, const xt::xtensor<double, 2>& act1,
                                  const xt::xtensor<double, 4>& act2, const xt::xtensor<double, 2>& F, int ncore,
                                  xt::xtensor<double, 2>& curvature);

} // namespace ATV::cpu::scf::internal
