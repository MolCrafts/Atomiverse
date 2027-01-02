/// @file cpu/semiempirical/internal/dftb2_filling.h
/// @brief Fixed-charge Fermi filling over a periodic restricted spectrum.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/core/path/internal/compensated_sum.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/electronic/k_points.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/electronic/internal/gfn1_fermi.h"
#include "atomiverse/electronic/smearing.h"

namespace ATV::cpu::semiempirical::internal
{

/// One chemical potential for all points, including a lone Gamma point.
/// Spectra are in eV, with the band index varying fastest.
class Dftb2Filling
{
  public:
    Dftb2Filling(const ATV::electronic::MonkhorstPack& mesh, int bands, double width_ev)
        : Dftb2Filling(electronic::sample_kpoints(mesh), bands, width_ev, mesh.validate())
    {
    }

    // Explicit quadratures need not have integer multiplicities.
    template <std::same_as<ATV::electronic::KPointList> List>
    Dftb2Filling(const List& list, int bands, double width_ev)
        : Dftb2Filling(electronic::sample_kpoints(list), bands, width_ev, 0)
    {
    }

  private:
    Dftb2Filling(std::vector<electronic::KPoint> points, int bands, double width_ev, std::size_t full_points)
        : points_(std::move(points)), full_points_(full_points), bands_(bands), width_(width_ev),
          energies_(points_.size() * bands), occupations_(energies_.size()), scales_(energies_.size()),
          active_(points_.size())
    {
        if (!std::isfinite(width_) || width_ < 0.)
            throw std::invalid_argument("DFTB: require a finite nonnegative Fermi width");
        if (!full_points_)
        {
            if (width_ == 0.)
                throw std::invalid_argument("DFTB: explicit thermal quadrature requires positive width");
            order_.reserve(energies_.size());
            for (std::size_t k = 0; k < points_.size(); ++k)
            {
                if (points_[k].weight < 0.)
                    throw std::invalid_argument("DFTB: occupation weights must be nonnegative");
                if (points_[k].weight == 0.)
                    continue;
                for (int i = 0; i < bands_; ++i)
                    order_.push_back(k * bands_ + i);
            }
        }
        else if (width_ > 0.)
        {
            levels_.reserve(full_points_ * bands_);
        }
    }

  public:
    void set_spectrum(std::size_t k, std::span<const double> energies)
    {
        if (k >= points_.size() || energies.size() != static_cast<std::size_t>(bands_))
            throw std::invalid_argument("DFTB: inconsistent k-point spectrum");
        std::ranges::copy(energies, energies_.data() + k * bands_);
    }

    /// Return the chemical potential [eV] for thermal charge screening only.
    std::optional<double> fill(double pairs)
    {
        const double target = 2. * pairs;
        if (!std::isfinite(pairs) || pairs < 0 || pairs > bands_)
            throw std::invalid_argument("DFTB: electron count outside orbital capacity");
        if (std::trunc(target) != target || (width_ == 0. && std::trunc(pairs) != pairs))
            throw std::invalid_argument("DFTB: require whole electrons and, at zero temperature, whole pairs");
        if (!std::ranges::all_of(energies_, [](double e) { return std::isfinite(e); }))
            throw std::invalid_argument("DFTB: nonfinite orbital energy");

        std::optional<ATV::electronic::internal::Gfn1Fermi> fermi;
        if (pairs == 0 || pairs == bands_)
        {
            std::ranges::fill(occupations_, pairs == 0 ? 0. : 2.);
        }
        else if (width_ == 0.)
        {
            fill_zero(static_cast<int>(pairs));
        }
        else
        {
            fermi = thermal_level(target);
        }

        // Only the contractions over k carry quadrature weights. Scaling C
        // by sqrt(n/2) gives P = 2 C C† and W = 2 C diag(epsilon) C†.
        ATV::path::internal::CompensatedSum count{};
        long double entropy = 0;
        long double band = 0;
        for (std::size_t k = 0; k < points_.size(); ++k)
        {
            active_[k] = 0;
            const double weight = points_[k].weight;
            for (int o = 0; o < bands_; ++o)
            {
                const auto i = k * bands_ + o;
                if (fermi)
                {
                    const double x = (energies_[i] - fermi->ref) / width_ - fermi->mu;
                    occupations_[i] = 2. * ATV::electronic::smear_f_spinless(x, fd);
                    entropy += weight * ATV::electronic::smear_entropy_band(x, 0., 1., fd);
                }
                const double n = occupations_[i];
                scales_[i] = std::sqrt(0.5 * n);
                if (n > 0)
                    active_[k] = o + 1;
                count += weight * n;
                band += weight * n * energies_[i];
            }
        }
        count_ = count.high;
        if (!std::isfinite(count_) || std::abs(target - count_) > 1e-9)
            throw std::runtime_error("DFTB: unresolved periodic electron count");
        entropy_ = static_cast<double>(entropy);
        band_ = static_cast<double>(band);
        return fermi ? std::optional{fermi->ref + width_ * fermi->mu} : std::nullopt;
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
    static constexpr auto fd = ATV::electronic::Smearing::fermi_dirac;

    std::array<double, 2> frontier_levels(double target)
    {
        if (!full_points_)
        {
            // Locate the frontier by cumulative weight. A partially
            // occupied level brackets itself, even at arbitrarily small kT.
            std::ranges::sort(order_, {}, [&](std::size_t i) { return energies_[i]; });
            ATV::path::internal::CompensatedSum remaining{target, 0.};
            for (std::size_t j = 0; j < order_.size(); ++j)
            {
                const auto i = order_[j];
                remaining += -2. * points_[i / bands_].weight;
                if (remaining.high <= 1e-13)
                {
                    const auto next = remaining.high < -1e-13 || j + 1 == order_.size() ? i : order_[j + 1];
                    return {energies_[i], energies_[next]};
                }
            }
            throw std::runtime_error("DFTB: insufficient weighted band capacity");
        }
        // The two frontier levels bracket the transition, even when
        // the last orbital on the full mesh contains just one electron.
        const auto electrons = full_points_ * static_cast<std::size_t>(target);
        const auto last = select_level((electrons - 1) / 2);
        const double next = electrons % 2 ? *last : *std::min_element(last + 1, levels_.cend());
        return {*last, next};
    }

    ATV::electronic::internal::Gfn1Fermi thermal_level(double target)
    {
        const auto frontier = frontier_levels(target);
        ATV::electronic::internal::Gfn1Fermi fermi(frontier.data(), 2, 1, width_);
        if (!std::isfinite(fermi.mu))
        {
            // A gap wider than the representable range in units of kT.
            fermi.ref = std::midpoint(frontier[0], frontier[1]);
            fermi.mu = 0.;
        }

        // Solve for (mu - ref)/kT. Sum deviations from the target at
        // each point before weighting so full bands cancel exactly.
        // dN/d(reduced mu) = sum w n(1-n/2). A step outside the
        // bracket bisects it instead. Retain the best count in a gap.
        double best = std::numeric_limits<double>::infinity();
        double best_mu = fermi.mu;
        for (int step = 0; step < 64; ++step)
        {
            ATV::path::internal::CompensatedSum residual{};
            double slope = 0.;
            for (std::size_t k = 0; k < points_.size(); ++k)
            {
                ATV::path::internal::CompensatedSum local{-target, 0.};
                for (int o = 0; o < bands_; ++o)
                {
                    const double x = (energies_[k * bands_ + o] - fermi.ref) / width_ - fermi.mu;
                    const double n = 2. * ATV::electronic::smear_f_spinless(x, fd);
                    local += n;
                    slope += points_[k].weight * n * (1. - 0.5 * n);
                }
                residual += points_[k].weight * local.high;
            }
            if (std::abs(residual.high) < best)
            {
                best = std::abs(residual.high);
                best_mu = fermi.mu;
            }
            if (best <= 1e-13)
                break;
            fermi.advance(residual.high, slope);
        }
        if (best > 1e-10)
            throw std::runtime_error("DFTB: periodic Fermi level did not converge");
        fermi.mu = best_mu;
        return fermi;
    }

    // Select the zero-based rank in expected linear time. Only the
    // eigenvalues need unfolding, never the orbitals or density matrices.
    std::vector<double>::const_iterator select_level(std::size_t rank)
    {
        levels_.clear();
        levels_.reserve(full_points_ * bands_);
        for (std::size_t k = 0; k < points_.size(); ++k)
        {
            const auto* first = energies_.data() + k * bands_;
            const auto copies = std::lround(points_[k].weight * static_cast<double>(full_points_));
            for (long j = 0; j < copies; ++j)
                levels_.insert(levels_.end(), first, first + bands_);
        }
        const auto level = levels_.begin() + static_cast<std::ptrdiff_t>(rank);
        std::ranges::nth_element(levels_, level);
        return level;
    }

    // At 0 K a common gap permits the same column count at every point.
    // Otherwise select the last occupied level on the full mesh.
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

        const auto target = full_points_ * pairs;
        const double mu = *select_level(target - 1);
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
    std::vector<std::size_t> order_;
    int bands_;
    double width_;
    std::vector<double> energies_, occupations_, scales_;
    std::vector<int> active_;
    double entropy_ = 0, count_ = 0, band_ = 0;
};

} // namespace ATV::cpu::semiempirical::internal
