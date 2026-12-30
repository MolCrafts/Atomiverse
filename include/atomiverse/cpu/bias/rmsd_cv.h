#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "atomiverse/cpu/bias/collective_variable.h"

namespace ATV::cuda::bias
{
class HarmonicBias;
}

namespace ATV::cpu::md
{
struct ForceRows;
}

namespace ATV::cpu::bias
{

/// @brief Equal-weight Cartesian RMSD after translation and proper rotation.
/// Use whole coordinates in angstroms. No periodic imaging is applied.
class RmsdCV final : public CollectiveVariable
{
  public:
    /// @brief Snapshot the fixed selection and its reference geometry.
    /// @param reference Nonempty Frame with unique owned tags and positions [Å].
    explicit RmsdCV(const Frame& reference);

    /// @brief Resolve reference tags to unique owned rows.
    /// @param frame Current Frame containing all selected atoms.
    void build(const Frame& frame) override;

    /// @brief Fit and optionally differentiate the RMSD.
    /// @param frame Current Cartesian positions [Å].
    /// @param grad Optional 3*nlocal dimensionless gradient in row-major order.
    /// @return RMSD [Å], zero below 1e-9 Å with zero gradient.
    double evaluate(const Frame& frame, double* grad) const override;

    /// @brief Identify this collective variable.
    /// @return Stable CV name.
    const char* name() const override { return "rmsd_cv"; }

  private:
    /// @cond
    friend class HarmonicBias;
    friend class Metadynamics;
    friend class Metadynamics1D;
    friend class OPES1D;
    friend class ATV::cuda::bias::HarmonicBias;
    /// @endcond
    double residuals(const Frame& frame, double* grad, bool packed = false) const;
    void add_bias(const Frame& frame, const double* residual, double rmsd, double scale, md::ForceRows out,
                  MetaF64x6* stress) const;
    void resolve_tags(std::span<const TagInt> tags) const;
    void resolve(const Frame& frame) const;

    TagIndex selection_;
    std::array<std::vector<double>, 3> reference_;
    mutable bool contiguous_ = false;
    double reference_norm2_ = 0;
    mutable std::vector<int> rows_;
    mutable std::vector<TagInt> resolved_tags_;
    mutable std::uint64_t revision_ = 0;
};

} // namespace ATV::cpu::bias
