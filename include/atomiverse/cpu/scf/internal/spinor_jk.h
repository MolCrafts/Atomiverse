#pragma once

#include <array>
#include <cstddef>

#include "atomiverse/cpu/scf/internal/complex_ghf.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"

namespace ATV::cpu::scf::internal
{
/// @brief Incremental direct J and K in alpha-then-beta spinor order.
class SpinorJK
{
  public:
    /// @brief Start fresh histories for a shell-only geometry.
    /// @param row_bytes Maximum storage for reusable shell quartets [bytes].
    explicit SpinorJK(const IntegralView& ints, std::size_t row_bytes = 0);
    /// @brief Contract a finite Hermitian density, retaining the last J and K [Ha].
    void step(const ComplexMatrix& density);
    const ComplexMatrix& coulomb() const { return j_; }
    const ComplexMatrix& exchange() const { return k_; }
    const ExactJK& engine() const { return engine_; }

  private:
    std::array<JKRequest, 4> requests();
    ExactJK engine_;
    std::array<RealMatrix, 4> densities_, exchange_;
    RealMatrix coulomb_;
    ComplexMatrix j_, k_;
};
} // namespace ATV::cpu::scf::internal
