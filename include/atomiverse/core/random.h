/// @file core/random.h
/// @brief Random draws that one seed repeats on every platform.
///
/// The standard fixes the numbers of `std::mt19937`, but leaves the algorithm
/// of its distributions to each library, so one seed would give one run with
/// libstdc++ and another with libc++. These draws state their algorithm and
/// give the numbers that libstdc++ 11 gives.
#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace ATV::random
{

/// A generator of uniform words of 32 or 64 bits, such as the Mersenne twisters.
template <typename G>
concept WordGenerator =
    std::uniform_random_bit_generator<G> && G::min() == 0 &&
    (G::max() == std::numeric_limits<std::uint32_t>::max() || G::max() == std::numeric_limits<std::uint64_t>::max());

/// @brief A uniform draw from [0, 1): one word of 64 bits, or two of 32, low word first.
template <WordGenerator G>
double canonical(G& rng)
{
    double value = 0;
    if constexpr (G::max() == std::numeric_limits<std::uint64_t>::max())
    {
        value = static_cast<double>(rng()) * 0x1p-64;
    }
    else
    {
        const auto low = static_cast<double>(rng());
        const auto high = static_cast<double>(rng());
        value = (low + high * 0x1p32) * 0x1p-64;
    }
    return value < 1 ? value : std::nextafter(1.0, 0.0);
}

/// @brief Uniform draws from [low, high).
class UniformReal
{
  public:
    explicit UniformReal(double low = 0, double high = 1) : low_(low), high_(high) {}

    template <WordGenerator G>
    double operator()(G& rng) const
    {
        return canonical(rng) * (high_ - low_) + low_;
    }

  private:
    double low_, high_;
};

/// @brief Uniform draws from the integers low..high, both included.
///
/// Lemire's multiplication method, doi:10.1145/3230636. A range wider than one
/// word of the generator is outside its contract.
template <std::integral Int>
class UniformInt
{
  public:
    UniformInt(Int low, Int high) : low_(low), span_(static_cast<std::uint64_t>(high) - static_cast<std::uint64_t>(low))
    {
    }

    template <WordGenerator G>
    Int operator()(G& rng) const
    {
        if (span_ == G::max())
        {
            return shifted(rng());
        }
        if constexpr (G::max() == std::numeric_limits<std::uint64_t>::max())
        {
            return shifted(scaled<std::uint64_t, unsigned __int128>(rng));
        }
        else
        {
            return shifted(scaled<std::uint32_t, std::uint64_t>(rng));
        }
    }

  private:
    [[nodiscard]] Int shifted(std::uint64_t draw) const
    {
        return static_cast<Int>(static_cast<std::uint64_t>(low_) + draw);
    }

    /// A draw from 0..span: the high word of draw * (span + 1).
    template <typename Word, typename Wide, WordGenerator G>
    Word scaled(G& rng) const
    {
        const auto count = static_cast<Word>(span_ + 1);
        Wide product = Wide{static_cast<Word>(rng())} * count;
        if (static_cast<Word>(product) < count)
        {
            const auto biased = static_cast<Word>(static_cast<Word>(-count) % count);
            while (static_cast<Word>(product) < biased)
                product = Wide{static_cast<Word>(rng())} * count;
        }
        return static_cast<Word>(product >> std::numeric_limits<Word>::digits);
    }

    Int low_;
    std::uint64_t span_;
};

/// @brief Gaussian draws by Marsaglia's polar method, which makes them in pairs:
///        the object keeps the second one for its next call.
class Normal
{
  public:
    explicit Normal(double mean = 0, double deviation = 1) : mean_(mean), deviation_(deviation) {}

    template <WordGenerator G>
    double operator()(G& rng)
    {
        if (has_spare_)
        {
            has_spare_ = false;
            return spare_ * deviation_ + mean_;
        }
        double x = 0;
        double y = 0;
        double square = 0;
        do
        {
            x = 2 * canonical(rng) - 1;
            y = 2 * canonical(rng) - 1;
            square = x * x + y * y;
        } while (square > 1 || square == 0);
        const double scale = std::sqrt(-2 * std::log(square) / square);
        spare_ = x * scale;
        has_spare_ = true;
        return y * scale * deviation_ + mean_;
    }

  private:
    double mean_, deviation_;
    double spare_ = 0;
    bool has_spare_ = false;
};

/// @brief An index into @p weights, drawn in proportion to its weight.
///        A single weight takes no random number.
template <WordGenerator G>
std::size_t weighted_index(const std::vector<double>& weights, G& rng)
{
    if (weights.size() < 2)
        return 0;
    const double total = std::accumulate(weights.begin(), weights.end(), 0.0);
    std::vector<double> cumulative(weights.size());
    std::transform_inclusive_scan(weights.begin(), weights.end(), cumulative.begin(), std::plus<>{},
                                  [total](double weight) { return weight / total; });
    cumulative.back() = 1;
    const auto chosen = std::lower_bound(cumulative.begin(), cumulative.end(), canonical(rng));
    return static_cast<std::size_t>(std::distance(cumulative.begin(), chosen));
}

} // namespace ATV::random
