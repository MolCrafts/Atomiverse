/// @file cpu/scf/internal/ubse.h
/// @brief Static dielectric shared by both spin channels of the BSE.
#pragma once

#include "atomiverse/cpu/scf/dense_matrix.h"

namespace ATV::cpu::scf::internal
{
class StaticScreening
{
  public:
    /// Factor I + 2 F diag(1/Delta) F^T from concatenated OV factors and positive QP gaps [Ha].
    StaticScreening(const RealMatrix& ov, const RealVector& gaps);

    /// Apply the inverse dielectric to auxiliary vectors in place.
    void screen(RealMatrix& rhs) const;

  private:
    RealMatrix lower_;
};
} // namespace ATV::cpu::scf::internal
