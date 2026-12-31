/// @file cpu/multiscale/internal/compensated_sum.h
/// @brief Retain signed products and their rounding errors until the final energy or momentum balance.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::multiscale::internal
{

// Add with FastTwoSum, keeping nonoverlapping nonzero parts from small to large.
// A single correction can itself lose a small exchange between opposing product tails.
class CompensatedSum
{
  public:
    void add(long double term)
    {
        if (term == 0)
            return;
        std::size_t kept = 0;
        for (std::size_t i = 0; i < count_; ++i)
        {
            long double other = parts_[i];
            if (std::abs(term) < std::abs(other))
                std::swap(term, other);
            const long double sum = term + other;
            const long double low = other - (sum - term);
            if (low != 0)
                parts_[kept++] = low;
            term = sum;
        }
        if (!std::isfinite(term))
            throw std::invalid_argument("Unresolved sum of energy or momentum increments");
        if (term != 0 && kept == parts_.size())
        {
            compress(term);
            return;
        }
        if (term != 0)
            parts_[kept++] = term;
        count_ = kept;
    }

    void add_product(long double a, long double b)
    {
        if (a == 0 || b == 0)
            return;
        const long double product = a * b;
        if (!std::isnormal(product))
            throw std::invalid_argument("Product outside the supported exponent range");
        add(std::fma(a, b, -product));
        add(product);
    }

    void add(const CompensatedSum& other, long double scale)
    {
        for (std::size_t i = 0; i < other.count_; ++i)
            add_product(scale, other.parts_[i]);
    }

    [[nodiscard]] long double extended_value() const
    {
        long double x = 0;
        for (std::size_t i = 0; i < count_; ++i)
            x += parts_[i];
        return x;
    }

    [[nodiscard]] double value() const
    {
        const long double x = extended_value();
        if (!(std::abs(x) <= std::numeric_limits<double>::max()) || (x != 0 && static_cast<double>(x) == 0))
            throw std::invalid_argument("Unrepresentable compensated sum");
        return static_cast<double>(x);
    }

  private:
    // Ascending inputs can leave many short, exactly mergeable tails. Sweep
    // back from the leading term, storing rounded sums only above unread parts.
    void compress(long double carry)
    {
        auto first = parts_.size();
        for (auto i = first; i > 0; --i)
        {
            long double other = parts_[i - 1];
            if (std::abs(carry) < std::abs(other))
                std::swap(carry, other);
            const long double sum = carry + other;
            if (!std::isfinite(sum))
                throw std::invalid_argument("Unresolved sum of energy or momentum increments");
            const long double low = other - (sum - carry);
            if (low != 0)
                parts_[--first] = sum;
            carry = low != 0 ? low : sum;
        }
        if (first == 0 && carry != 0)
            throw std::invalid_argument("Unresolved sum of energy or momentum increments");
        count_ = 0;
        if (carry != 0)
            parts_[count_++] = carry;
        for (; first < parts_.size(); ++first)
            parts_[count_++] = parts_[first];
    }

    // Fixed storage for the hot path. Only the first count_ entries participate in the expansion.
    std::array<long double, 128> parts_{};
    std::size_t count_ = 0;
};

} // namespace ATV::cpu::multiscale::internal
