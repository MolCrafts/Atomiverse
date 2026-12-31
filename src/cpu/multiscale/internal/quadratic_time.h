/// @file cpu/multiscale/internal/quadratic_time.h
/// @brief Exact signs at roots of quadratics with binary floating-point inputs.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ATV::cpu::multiscale::internal
{

// All input fields are dyadic. Store only the occupied range of base-2^32
// words, lowest first. This keeps subtraction and products exact even when
// the input spans the entire binary64 exponent range.
class Dyadic
{
  public:
    Dyadic() = default;

    explicit Dyadic(double x)
    {
        if (x == 0)
            return;
        sign_ = x > 0 ? 1 : -1;
        const int exponent = std::ilogb(x);
        low_ = (exponent >= 0 ? exponent : exponent - 31) / 32;
        double mantissa = std::ldexp(std::abs(x), -32 * low_);
        for (;;)
        {
            const auto word = static_cast<std::uint32_t>(mantissa);
            words_.push_back(word);
            mantissa = (mantissa - word) * 0x1p32;
            if (mantissa == 0)
                break;
            --low_;
        }
        std::ranges::reverse(words_);
    }

    [[nodiscard]] int sign() const { return sign_; }

    Dyadic operator-() const
    {
        Dyadic result = *this;
        result.sign_ = -sign_;
        return result;
    }

    Dyadic operator+(const Dyadic& other) const
    {
        if (!sign_ || !other.sign_)
            return sign_ ? *this : other;
        const int operation = sign_ * other.sign_;
        if (operation < 0 && smaller_magnitude(other))
            return other + *this;
        Dyadic result;
        result.sign_ = sign_;
        result.low_ = std::min(low_, other.low_);
        std::int64_t carry = 0;
        for (int k = result.low_; k < std::max(high(), other.high()); ++k)
        {
            carry += word(k) + operation * other.word(k);
            result.words_.push_back(static_cast<std::uint32_t>(carry));
            carry >>= 32;
        }
        if (carry)
            result.words_.push_back(static_cast<std::uint32_t>(carry));
        result.trim();
        return result;
    }

    Dyadic operator-(const Dyadic& other) const { return *this + (-other); }
    bool operator<(const Dyadic& other) const { return (*this - other).sign() < 0; }

    Dyadic operator*(const Dyadic& other) const
    {
        Dyadic result;
        if (!sign_ || !other.sign_)
            return result;
        result.sign_ = sign_ * other.sign_;
        result.low_ = low_ + other.low_;
        result.words_.resize(words_.size() + other.words_.size());
        for (std::size_t i = 0; i < words_.size(); ++i)
        {
            std::uint64_t carry = 0;
            for (std::size_t j = 0; j < other.words_.size(); ++j)
            {
                carry += static_cast<std::uint64_t>(words_[i]) * other.words_[j] + result.words_[i + j];
                result.words_[i + j] = static_cast<std::uint32_t>(carry);
                carry >>= 32;
            }
            result.words_[i + other.words_.size()] = static_cast<std::uint32_t>(carry);
        }
        result.trim();
        return result;
    }

  private:
    [[nodiscard]] int high() const { return low_ + static_cast<int>(words_.size()); }
    [[nodiscard]] std::int64_t word(int k) const { return k < low_ || k >= high() ? 0 : words_[k - low_]; }

    [[nodiscard]] bool smaller_magnitude(const Dyadic& other) const
    {
        for (int k = std::max(high(), other.high()) - 1; k >= std::min(low_, other.low_); --k)
        {
            if (word(k) != other.word(k))
                return word(k) < other.word(k);
        }
        return false;
    }

    void trim()
    {
        while (!words_.empty() && !words_.back())
            words_.pop_back();
        if (words_.empty())
        {
            sign_ = 0;
        }
        else
        {
            const auto first = std::ranges::find_if(words_, [](auto v) { return v != 0; });
            low_ += static_cast<int>(first - words_.begin());
            words_.erase(words_.begin(), first);
        }
    }

    int sign_ = 0, low_ = 0;
    std::vector<std::uint32_t> words_;
};

struct Polynomial
{
    Dyadic a, b, c;
    Polynomial operator-() const { return {-a, -b, -c}; }
};

// Time = (m + branch * sqrt(discriminant)) / d, with d positive.
// Reduce a polynomial at that time to u + v sqrt(discriminant), scaled
// by d^2. Opposing signs require a comparison of squares.
struct Time
{
    Dyadic m, d{1}, discriminant;
    int branch = 0;

    [[nodiscard]] int sign(const Dyadic& u, const Dyadic& v) const
    {
        const int radical = branch * v.sign();
        if (radical == 0 || radical == u.sign())
            return u.sign();
        if (u.sign() == 0)
            return radical;
        return u.sign() * (u * u - v * v * discriminant).sign();
    }

    [[nodiscard]] int compare(const Dyadic& value) const { return sign(m - d * value, Dyadic(1)); }

    [[nodiscard]] int evaluate(const Polynomial& p) const
    {
        const auto am = p.a * m;
        const auto bd = p.b * d;
        const auto u = (am + bd) * m + p.c * d * d;
        if (!branch)
            return u.sign();
        return sign(u + p.a * discriminant, am + am + bd);
    }
};

} // namespace ATV::cpu::multiscale::internal
