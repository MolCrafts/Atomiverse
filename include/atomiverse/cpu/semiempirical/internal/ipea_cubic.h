#pragma once

namespace ATV::cpu::semiempirical::internal
{

// The published form uses the atomic charge, the negative of our excess
// population. The derivative with respect to each constituent shell is the
// same.
struct IpeaCubic
{
    double gamma;
    [[nodiscard]] double potential(double excess) const { return -gamma * excess * excess; }
    [[nodiscard]] double energy(double excess) const { return potential(excess) * excess / 3; }
};

} // namespace ATV::cpu::semiempirical::internal
