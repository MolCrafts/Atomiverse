#pragma once

#include "xtb_multipoles.h"
#include <algorithm>
#include <numeric>

namespace ATV::cpu::semiempirical::internal
{
// Split <i|r|j> into the Mulliken term (A+B) S_ij / 2 and a first
// moment about the midpoint. Only the latter needs Gaussian integrals.
template <bool Gradient>
class CenteredDipole
{
    using Block = MultipoleBlock<Gradient, false>;
    Block block_;

  public:
    bool evaluate(const basis::Shell& a, const basis::Shell& b, const double d[3], double r2,
                  const std::array<double, 3>& field)
    {
        if (field == std::array<double, 3>{})
            return false;
        const double alpha = std::ranges::min(a.prim, {}, &basis::Prim::a).a;
        const double beta = std::ranges::min(b.prim, {}, &basis::Prim::a).a;
        if (alpha * beta * r2 > kMultipoleCutoff * (alpha + beta))
            return false;
        const double left[] = {0.5 * d[0], 0.5 * d[1], 0.5 * d[2]};
        const double right[] = {-left[0], -left[1], -left[2]};
        block_.contract(a, left, b, right, r2);
        return true;
    }

    [[nodiscard]] double projection(int i, int j, const std::array<double, 3>& field) const
    {
        const auto& raw = block_.ao[i][j];
        return std::inner_product(field.begin(), field.end(), raw.begin() + Block::kDipole, 0.);
    }

    [[nodiscard]] double derivative(int i, int j, int axis, const std::array<double, 3>& field) const
        requires Gradient
    {
        // The integral derivative holds the origin fixed. The midpoint
        // moves by half the displacement of A. Translation gives dB = -dA.
        const auto& raw = block_.ao[i][j];
        double value = -0.5 * field[axis] * raw[Block::kOverlap];
        for (int k = 0; k < 3; ++k)
            value += field[k] * raw[Block::derivative_offset(Block::kDipole + k) + axis];
        return value;
    }
};
} // namespace ATV::cpu::semiempirical::internal
