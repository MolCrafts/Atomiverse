/// @file cpu/bias/dihedral_cv.h
/// @brief Four-atom dihedral collective variable ξ = φ [rad].
#pragma once

#include <cstdint>

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/bias/collective_variable.h"

namespace ATV::cuda::bias {
class HarmonicBias;
}

namespace ATV {
namespace cpu {
namespace bias {

/// @brief ξ = torsion φ(i–j–k–l) ∈ (−π, π] [rad]; gradients via dihedral_geom.
class DihedralCV : public CollectiveVariable {
  public:
    /// @param tag_i Tag of atom i.
    /// @param tag_j Tag of atom j.
    /// @param tag_k Tag of atom k.
    /// @param tag_l Tag of atom l.
    DihedralCV(TagInt tag_i, TagInt tag_j, TagInt tag_k, TagInt tag_l);

    void build(const cpu::Frame& frame) override;
    double evaluate(const cpu::Frame& frame, double* grad) const override;
    const char* name() const override { return "dihedral_cv"; }

  private:
    friend class HarmonicBias;
    friend class ATV::cuda::bias::HarmonicBias;
    TagInt tags_[4];
    mutable int rows_[4]{};
    mutable std::uint64_t revision_ = 0;
};

} // namespace bias
} // namespace cpu
} // namespace ATV
