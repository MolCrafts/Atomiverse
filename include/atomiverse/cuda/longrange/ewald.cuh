/// @file cuda/longrange/ewald.cuh
/// @brief Reciprocal-space Ewald summation — CUDA.
///
/// GPU mirror of `cpu::KSpaceEwald`. Adds the long-range reciprocal sum, the
/// self-energy and the neutralizing background of a charged cell on top of
/// the real-space `cuda::CoulLong`. Single-GPU (the structure-factor sum is
/// over `frame.n_local()` atoms). The integer mode set is chosen at build;
/// wave vectors, weights, volume and the six-component reciprocal virial
/// follow the published device cell (`Box::revision`), so deform and
/// barostats run without a rebuild. The cutoff sphere is not re-chosen when
/// the cell changes.
///
/// Cross-driver component: bind explicitly to the force phase. Shares the
/// splitting parameter α with `cuda::CoulLong`.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/core/precision.h"
#include "atomiverse/cuda/component/curvature_protocol.cuh"
#include "atomiverse/cuda/longrange/kspace.cuh"

namespace ATV::cuda
{

/// @brief Reciprocal-space Ewald summation for periodic electrostatics (CUDA).
class KSpaceEwald : public KSpace, public CurvatureSource
{
  public:
    /// @brief Set the Ewald split and reciprocal cutoff.
    /// @param alpha Splitting parameter [1/length], `alpha > 0`. Match CoulLong.
    /// @param accuracy Relative cutoff target, `0 < accuracy < 1`.
    /// @throws std::invalid_argument if either parameter is outside its range.
    explicit KSpaceEwald(double alpha, double accuracy = 1e-5);
    ~KSpaceEwald() override;

    [[nodiscard]] std::string name() const override { return "ewald"; }

    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] LongRangeContract long_range_contract() const override
    {
        return {LongRangeRole::ReciprocalSpace, static_cast<AccReal>(alpha_), static_cast<AccReal>(0),
                static_cast<AccReal>(accuracy_)};
    }

    /// @brief Record whether a consumer reads stress (enables the virial).
    /// @param required True iff a downstream consumer reads stress.

    // Charge-dependent background data (PME also captures it in a graph)
    // is fixed at build; reject edits until that cache has an update path.
    [[nodiscard]] bool supports_input_changes(InputChange changes) const override
    {
        return !has_input_change(changes, InputChange::Identity) && !has_input_change(changes, InputChange::Charge);
    }
    CurvatureSource* as_curvature_source() override { return this; }
    /// @brief Reciprocal-space \(H u\), Laplacian and Laplacian gradient
    ///        from the structure factor of the step's force launch.
    void add_curvature(const LaunchContext& ctx, const CurvatureRows& rows) override;

    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    double alpha_;
    double accuracy_;
    /// Background energy times volume, k_e π Q² / (2α²) [eV·Å³].
    double background_coef_ = 0;

    int ng_ = 0;                 ///< Number of reciprocal vectors.
    int* d_modes_ = nullptr;     ///< Integer modes (m0, m1, m2) per vector.
    void* d_tables_ = nullptr;   ///< Cell revision of the k tables.
    double* d_virial_ = nullptr; ///< 6 × ng strain coefficients.
    // Device reciprocal vectors + kernel weight, and structure-factor scratch.
    double* d_kx_ = nullptr;
    double* d_ky_ = nullptr;
    double* d_kz_ = nullptr;
    double* d_kw_ = nullptr; ///< 2 exp(-k²/4α²)/k².
    double* d_sr_ = nullptr; ///< Re S(k).
    double* d_si_ = nullptr; ///< Im S(k).
    double* d_tr_ = nullptr; ///< Re T(k) = Σ q_j (k·u_j) cos(k·r_j).
    double* d_ti_ = nullptr; ///< Im T(k).
};

} // namespace ATV::cuda
