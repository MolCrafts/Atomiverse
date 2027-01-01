/// @file cpu/semiempirical/internal/dftb2_filling.h
/// @brief Fixed-charge Fermi filling over a periodic restricted spectrum.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/electronic/k_points.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/electronic/smearing.h"

namespace ATV::cpu::semiempirical::internal
{

/// One chemical potential for all points, including a lone Gamma point.
/// Spectra are in eV, with the band index varying fastest.
class Dftb2Filling
{
  public:
    Dftb2Filling(const ATV::electronic::MonkhorstPack& mesh, int bands, double width_ev)
        : points_(electronic::sample_kpoints(mesh)), full_points_(mesh.validate()), bands_(bands), width_(width_ev),
          energies_(points_.size() * bands), weights_(energies_.size()), occupations_(energies_.size()),
          scales_(energies_.size()), active_(points_.size())
    {
        for (std::size_t k = 0; k < points_.size(); ++k)
            std::fill_n(weights_.data() + k * bands_, bands_, points_[k].weight);
    }

    void set_spectrum(std::size_t k, std::span<const double> energies)
    {
        if (k >= points_.size() || energies.size() != static_cast<std::size_t>(bands_))
            throw std::invalid_argument("DFTB2: inconsistent k-point spectrum");
        std::ranges::copy(energies, energies_.data() + k * bands_);
    }

    /// Return the chemical potential [eV] for thermal charge screening only.
    std::optional<double> fill(double pairs)
    {
        constexpr auto fd = ATV::electronic::Smearing::fermi_dirac;
        const double target = 2. * pairs;
        if (!std::isfinite(pairs) || pairs < 0 || pairs > bands_)
            throw std::invalid_argument("DFTB2: electron count outside orbital capacity");
        if (std::trunc(target) != target || (width_ == 0. && std::trunc(pairs) != pairs))
            throw std::invalid_argument("DFTB: require whole electrons and, at zero temperature, whole pairs");
        const bool thermal = width_ != 0. && pairs > 0 && pairs < bands_;
        double mu = 0;
        if (!thermal)
        {
            if (!std::ranges::all_of(energies_, [](double e) { return std::isfinite(e); }))
                throw std::invalid_argument("DFTB2: nonfinite orbital energy");
            if (pairs == 0 || pairs == bands_)
            {
                std::ranges::fill(occupations_, pairs == 0 ? 0. : 2.);
            }
            else
            {
                fill_zero(static_cast<int>(pairs));
            }
        }
        else
        {
            mu = ATV::electronic::find_fermi_level(energies_, weights_, target, width_, fd);
        }

        // Refine the shared solver's 1e-10 count for tighter SCC thresholds.
        // dN/dmu = sum w n(1-n/2)/kT. A filled gap may have zero slope.
        for (int step = 0; step < 4; ++step)
        {
            long double count = 0;
            double slope = 0;
            for (std::size_t i = 0; i < energies_.size(); ++i)
            {
                if (thermal)
                    occupations_[i] = ATV::electronic::smear_f_band(energies_[i], mu, width_, fd);
                const double n = occupations_[i];
                count += weights_[i] * n;
                slope += weights_[i] * n * (1. - 0.5 * n);
            }
            count_ = static_cast<double>(count);
            const double error = target - count_;
            if (!thermal || std::abs(error) <= 1e-13 || slope == 0 || step == 3)
                break;
            mu += error * width_ / slope;
        }
        if (!std::isfinite(count_) || std::abs(target - count_) > 1e-9)
            throw std::runtime_error("DFTB2: unresolved periodic electron count");

        // Only the contractions over k carry quadrature weights. Scaling C
        // by sqrt(n/2) gives P = 2 C C† and W = 2 C diag(epsilon) C†.
        long double entropy = 0;
        long double band = 0;
        for (std::size_t k = 0; k < points_.size(); ++k)
        {
            active_[k] = 0;
            for (int o = 0; o < bands_; ++o)
            {
                const auto i = k * bands_ + o;
                const double n = occupations_[i];
                scales_[i] = std::sqrt(0.5 * n);
                if (n > 0)
                    active_[k] = o + 1;
                if (thermal)
                    entropy += weights_[i] * ATV::electronic::smear_entropy_band(energies_[i], mu, width_, fd);
                band += weights_[i] * n * energies_[i];
            }
        }
        entropy_ = static_cast<double>(entropy);
        band_ = static_cast<double>(band);
        return thermal ? std::optional{mu} : std::nullopt;
    }

    [[nodiscard]] const auto& points() const { return points_; }
    [[nodiscard]] double width() const { return width_; }
    [[nodiscard]] int bands() const { return bands_; }
    [[nodiscard]] int active_columns(std::size_t k) const { return active_[k]; }
    [[nodiscard]] std::span<const double> column_scales(std::size_t k) const
    {
        return {scales_.data() + k * bands_, static_cast<std::size_t>(active_[k])};
    }

    // Traverse the contiguous dimension of the real Gamma and complex Bloch matrices.
    void scale_columns(std::size_t k, linalg::RealMatrix& c) const
    {
        for (int o = 0; o < active_[k]; ++o)
        {
            const double scale = scales_[k * bands_ + o];
            for (int mu = 0; mu < bands_; ++mu)
                c(mu, o) *= scale;
        }
    }

    void scale_columns(std::size_t k, linalg::CplxMatrix& c) const
    {
        const auto scales = column_scales(k);
        for (int mu = 0; mu < bands_; ++mu)
        {
            for (int o = 0; o < active_[k]; ++o)
                c(mu, o) *= scales[o];
        }
    }

    [[nodiscard]] const auto& occupations() const { return occupations_; }
    [[nodiscard]] double entropy() const { return entropy_; }
    [[nodiscard]] double electron_count() const { return count_; }
    [[nodiscard]] double band_energy() const { return band_; }

  private:
    // At 0 K a common gap permits the same column count at every point.
    // Otherwise select the last occupied level on the full mesh. Only
    // eigenvalues need unfolding, never the orbitals or density matrices.
    void fill_zero(int pairs)
    {
        constexpr double tol = 1e-12 * units::kHartreeInEv;
        double top = -std::numeric_limits<double>::infinity();
        double bottom = std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < points_.size(); ++k)
        {
            const auto frontier = k * bands_ + pairs;
            top = std::max(top, energies_[frontier - 1]);
            bottom = std::min(bottom, energies_[frontier]);
        }
        if (bottom > top + tol)
        {
            std::ranges::fill(occupations_, 0.);
            for (std::size_t k = 0; k < points_.size(); ++k)
                std::fill_n(occupations_.data() + k * bands_, pairs, 2.);
            return;
        }

        levels_.clear();
        levels_.reserve(full_points_ * bands_);
        for (std::size_t k = 0; k < points_.size(); ++k)
        {
            const auto* first = energies_.data() + k * bands_;
            const auto copies = std::lround(points_[k].weight * static_cast<double>(full_points_));
            for (long j = 0; j < copies; ++j)
                levels_.insert(levels_.end(), first, first + bands_);
        }
        const auto target = full_points_ * pairs;
        const auto last = levels_.begin() + static_cast<std::ptrdiff_t>(target - 1);
        std::ranges::nth_element(levels_, last);
        const double mu = *last;
        // Share any partially occupied multiplet equally, including +/-k.
        std::size_t below = 0;
        std::size_t tied = 0;
        for (double e : levels_)
        {
            if (e < mu - tol)
            {
                ++below;
            }
            else if (e <= mu + tol)
            {
                ++tied;
            }
        }
        const double fraction = 2. * static_cast<double>(target - below) / static_cast<double>(tied);
        for (std::size_t i = 0; i < energies_.size(); ++i)
            occupations_[i] = energies_[i] < mu - tol ? 2. : (energies_[i] <= mu + tol ? fraction : 0.);
    }

    std::vector<electronic::KPoint> points_;
    std::size_t full_points_;
    std::vector<double> levels_;
    int bands_;
    double width_;
    std::vector<double> energies_, weights_, occupations_, scales_;
    std::vector<int> active_;
    double entropy_ = 0, count_ = 0, band_ = 0;
};

} // namespace ATV::cpu::semiempirical::internal
