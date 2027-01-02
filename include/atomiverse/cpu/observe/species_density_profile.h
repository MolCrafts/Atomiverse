/// @file cpu/observe/species_density_profile.h
/// @brief SpeciesDensityProfile — per-species number-density profile ρ_s(z).
///
/// Bins owned atoms of each requested `kAtom_type` along \(z\) into instantaneous and run-mean number
/// densities. Together with `PotentialProfile` (charge only) it resolves the layering of an electric
/// double layer.
///
/// Frame-immutable Observer; does **not** move atoms or touch charges. Bin
/// volume is `Lx · Ly · dz` from the Frame box at each launch.
///
/// Window coordinates, widths and centers use the run length unit. Number
/// densities use its inverse cube. In metal units these are Å and Å⁻³.
///
/// Refs: Marin-Laflèche et al., JOSS 5, 2373 (2020), DOI 10.21105/joss.02373;
/// Merlet et al., JPCC 115, 16613 (2011) (graphite + CG IL interfacial
/// profiles).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/observer.h"

namespace ATV::cpu
{

/// @brief Per-species planar number-density profile observer.
///
/// Construct with the species type ids and the \(z\) bin window. Parameters
/// are ctor args — no public Config bag. Bind at MD `end_of_step` (default);
/// each launch overwrites the instantaneous profile and accumulates the
/// run mean.
class SpeciesDensityProfile : public Observer
{
  public:
    /// @brief Construct a planar per-species density-profile observer.
    /// @param species_types Atom type ids, distinct, one entry per species; must be
    ///        non-empty (e.g. `{cation_type, anion_type}`).
    /// @param n_bins Number of bins along \(z\) (must be \(> 0\)).
    /// @param z_min Left edge of the binning window in run length units.
    /// @param z_max Right edge of the binning window in run length units (\(> z_{\min}\)).
    /// @throws std::invalid_argument on empty or duplicate type list, non-positive bin
    ///         count, or a nonfinite or nonpositive bin width.
    SpeciesDensityProfile(std::vector<int> species_types, int n_bins, double z_min, double z_max)
        : types_(std::move(species_types)), n_bins_(n_bins), z_min_(z_min), z_max_(z_max)
    {
        if (types_.empty())
            throw std::invalid_argument("SpeciesDensityProfile: need at least one species type");
        if (n_bins_ <= 0)
            throw std::invalid_argument("SpeciesDensityProfile: n_bins must be > 0");
        for (auto it = types_.begin(); it != types_.end(); ++it)
        {
            if (std::find(types_.begin(), it, *it) != it)
                throw std::invalid_argument("SpeciesDensityProfile: species types must be distinct");
        }
        dz_ = (z_max_ - z_min_) / static_cast<double>(n_bins_);
        if (!(dz_ > 0) || !std::isfinite(dz_))
        {
            throw std::invalid_argument("SpeciesDensityProfile: need finite z_min < z_max and positive "
                                        "finite bin width");
        }
        counts_.assign(types_.size(), 0);
        const std::size_t cells = types_.size() * static_cast<std::size_t>(n_bins_);
        next_density_.resize(cells);
        next_counts_.resize(types_.size());
        density_.assign(cells, 0.0);
        mean_sum_.assign(cells, 0.0);
    }

    /// @brief Component identifier.
    /// @return `"species_density_profile"`.
    [[nodiscard]] std::string name() const override { return "species_density_profile"; }

    /// @brief Default phase: end of MD step (after integration).
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::end_of_step, +46)};
    }

    /// @brief Bin owned atoms per species; refresh instantaneous + mean.
    /// @param ctx Launch context (frame + optional domain decomposition).
    /// @throws std::invalid_argument for a nonfinite selected z coordinate or
    ///         an unrepresentable bin volume, reciprocal or density.
    void launch(const LaunchContext& ctx) override;

    /// @brief Number of species (size of the type list).
    [[nodiscard]] std::size_t n_species() const { return types_.size(); }

    /// @brief Atom type id for species `s`.
    /// @param s Species index in \([0, n_{\mathrm{species}})\).
    /// @return Type id.
    [[nodiscard]] int species_type(std::size_t s) const { return types_.at(s); }

    /// @brief Number of bins.
    /// @return \(n_{\mathrm{bins}}\).
    [[nodiscard]] int n_bins() const { return n_bins_; }

    /// @brief Bin width \(\Delta z = (z_{\max}-z_{\min})/n_{\mathrm{bins}}\).
    /// @return \(\Delta z\) in run length units.
    [[nodiscard]] double dz() const { return dz_; }

    /// @brief Bin-center coordinate in run length units.
    /// @param i Bin index in \([0, n_{\mathrm{bins}})\).
    /// @return \(z_i = z_{\min} + (i+\tfrac12)\Delta z\).
    [[nodiscard]] double z_center(int i) const
    {
        if (i < 0 || i >= n_bins_)
            throw std::out_of_range("SpeciesDensityProfile: bin out of range");
        return z_min_ + (static_cast<double>(i) + 0.5) * dz_;
    }

    /// @brief Instantaneous density profile of species `s` from the last
    ///        launch, one value per bin in inverse cubic run length units.
    /// @param s Species index.
    /// @return Pointer to `n_bins()` contiguous values.
    [[nodiscard]] const double* density(std::size_t s) const
    {
        return density_.data() + s * static_cast<std::size_t>(n_bins_);
    }

    /// @brief Run-mean density profile of species `s` over all launches
    ///        since construction or the last `reset()`, in inverse cubic run
    ///        length units.
    /// @param s Species index.
    /// @param i Bin index.
    /// @return \(\langle\rho_s(z_i)\rangle\); 0 before the first launch.
    [[nodiscard]] double mean_density(std::size_t s, int i) const
    {
        if (n_samples_ == 0)
            return 0.0;
        return mean_sum_[s * static_cast<std::size_t>(n_bins_) + static_cast<std::size_t>(i)] /
               static_cast<double>(n_samples_);
    }

    /// @brief Number of accumulated launches in the run mean.
    /// @return Sample count.
    [[nodiscard]] long n_samples() const { return n_samples_; }

    /// @brief Atoms of species `s` binned in the last launch (inside window).
    /// @param s Species index.
    /// @return Count of binned atoms.
    [[nodiscard]] long binned_count(std::size_t s) const { return counts_.at(s); }

    /// @brief Clear the run-mean accumulation (instantaneous kept).
    void reset()
    {
        std::ranges::fill(mean_sum_, 0.0);
        n_samples_ = 0;
    }

  private:
    std::vector<int> types_;
    int n_bins_;
    double z_min_, z_max_, dz_ = 0.0;

    std::vector<double> next_density_;
    std::vector<long> next_counts_;
    std::vector<double> density_;  ///< instantaneous [n_species × n_bins]
    std::vector<double> mean_sum_; ///< Σ over launches [n_species × n_bins]
    std::vector<long> counts_ = {};
    long n_samples_ = 0;
};

} // namespace ATV::cpu
