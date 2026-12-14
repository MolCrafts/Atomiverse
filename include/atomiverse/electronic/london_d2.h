#pragma once

#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>

namespace ATV::electronic {

/// @brief Explicit periodic Grimme D2 interaction in potential-provider order.
class LondonD2 {
  public:
    /// @brief One species in QE London input units.
    struct Species {
        double c6_ry_bohr6; ///< Dispersion coefficient [Ry Bohr⁶].
        double radius_bohr; ///< Damping radius [Bohr].
    };

    /// @brief Mixed pair constants in atomic units.
    struct Pair {
        double strength; ///< Scaled coefficient [Ha Bohr⁶].
        double slope;    ///< Damping slope [1/Bohr].
    };

    /// @brief Tabulate all mixed interactions.
    /// @param scale Dimensionless London s6.
    /// @param cutoff_bohr Inclusive image cutoff [Bohr].
    /// @param species One coefficient and radius per potential [Ry Bohr⁶, Bohr].
    LondonD2(double scale, double cutoff_bohr, const std::vector<Species>& species)
        : cutoff_(cutoff_bohr), count_(species.size()) {
        if (!std::isfinite(scale) || scale < 0 || !std::isfinite(cutoff_)
            || cutoff_ <= 0 || species.empty())
            throw std::invalid_argument("LondonD2: invalid scale, cutoff or species count");
        for (const auto& item : species)
            if (!std::isfinite(item.c6_ry_bohr6) || item.c6_ry_bohr6 < 0
                || !std::isfinite(item.radius_bohr) || item.radius_bohr <= 0)
                throw std::invalid_argument("LondonD2: require C6 >= 0 and radius > 0");
        pairs_.reserve(count_ * count_);
        for (const auto& first : species)
            for (const auto& second : species) {
                const double strength = 0.5 * scale * std::sqrt(first.c6_ry_bohr6)
                                        * std::sqrt(second.c6_ry_bohr6);
                const double slope = 20 / (first.radius_bohr + second.radius_bohr);
                if (!std::isfinite(strength) || !std::isfinite(slope) || slope <= 0)
                    throw std::invalid_argument("LondonD2: invalid mixed pair");
                pairs_.push_back({strength, slope});
            }
    }

    /// @brief Image cutoff.
    /// @return Radius [Bohr].
    double cutoff() const { return cutoff_; }
    /// @brief Number of parameterized species.
    /// @return Species count.
    std::size_t size() const { return count_; }
    /// @brief Contiguous mixed coefficients in row-major species order.
    /// @return Borrowed pair table [Ha Bohr⁶, 1/Bohr].
    std::span<const Pair> pairs() const { return pairs_; }
    /// @brief Mixed interaction for two potential indices.
    /// @param first First species index.
    /// @param second Second species index.
    /// @return Scaled coefficient and slope [Ha Bohr⁶, 1/Bohr].
    Pair pair(std::size_t first, std::size_t second) const {
        if (first >= count_ || second >= count_)
            throw std::out_of_range("LondonD2: missing species");
        return pairs_[first * count_ + second];
    }

  private:
    double cutoff_;
    std::size_t count_;
    std::vector<Pair> pairs_;
};

} // namespace ATV::electronic
