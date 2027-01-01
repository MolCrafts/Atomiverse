/// @file cpu/semiempirical/internal/gfn1_filling.h
/// @brief Restricted GFN1 occupations and density contractions.
#pragma once

#include "atomiverse/core/path/internal/compensated_sum.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/electronic/internal/gfn1_fermi.h"
#include "atomiverse/electronic/smearing.h"
#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>

namespace ATV::cpu::semiempirical::internal
{

class Gfn1Filling
{
  public:
    static constexpr double reference_kb_eh = 3.166808578545117e-6;
    struct HartreeWidth
    {
        double value;
    };
    Gfn1Filling(int orbitals, int pairs, double kelvin, int unpaired = 0)
        : Gfn1Filling(orbitals, pairs, HartreeWidth{ATV::electronic::internal::Gfn1Fermi::width(kelvin)}, unpaired)
    {
        // Open shells use the k_B [Eh/K] of the reference data.
        // Preserve the existing paired GFN1 and DFTB width convention.
        if (unpaired && width_ > 0)
            width_ = kelvin * reference_kb_eh;
    }
    Gfn1Filling(int orbitals, int pairs, HartreeWidth width, int unpaired = 0) : width_(width.value)
    {
        if (!std::isfinite(width_) || width_ < 0)
            throw std::invalid_argument("Invalid Fermi width");
        if (orbitals <= 0)
            throw std::invalid_argument("GFN1: expected a positive orbital count");
        occ_.resize(orbitals);
        reset_counts(pairs, unpaired);
        if (width_ > 0)
            alpha_.resize(orbitals);
        eps_.resize(orbitals);
        scaled_.resize({occ_.size(), occ_.size()});
    }

    // Reuse the spectrum and density storage at fixed width for another spin sector.
    void reset_counts(int pairs, int unpaired)
    {
        const int orbitals = static_cast<int>(occ_.size());
        if (pairs < 0 || pairs > orbitals || unpaired < 0 || unpaired > orbitals - pairs)
            throw std::invalid_argument("GFN1: electron count outside orbital capacity");
        pairs_ = pairs;
        unpaired_ = unpaired;
        entropy_ = 0;
        std::fill_n(occ_.begin(), pairs, 2.);
        std::fill_n(occ_.begin() + pairs, unpaired, 1.);
        std::fill(occ_.begin() + pairs + unpaired, occ_.end(), 0.);
    }

    // Sorted orbital energies [Eh]. Entropy includes both spins in units of kB.
    // A positive frontier tolerance opts paired zero-width spectra into equal
    // filling of levels indistinguishable at the chemical potential [Eh].
    void fill(const linalg::RealVector& spectrum, double to_ha = 1., double frontier_tol_ha = 0.)
    {
        if (spectrum.size() != occ_.size())
            throw std::invalid_argument("GFN1: spectrum size mismatch");
        for (std::size_t i = 0; i < occ_.size(); ++i)
        {
            if (!std::isfinite(spectrum[i]) || (i && spectrum[i] < spectrum[i - 1]))
                throw std::invalid_argument("GFN1: expected a finite sorted spectrum");
            eps_[i] = spectrum[i] * to_ha;
        }
        entropy_ = 0;
        if (width_ > 0)
        {
            entropy_ = thermal_occupations(eps_, width_, pairs_, pairs_ + unpaired_, occ_, alpha_);
            return;
        }
        // The frontier can split or move at the next SCC step.
        reset_counts(pairs_, unpaired_);
        if (frontier_tol_ha <= 0 || unpaired_ != 0 || pairs_ == 0 || pairs_ == static_cast<int>(occ_.size()))
            return;
        const double top = eps_[pairs_ - 1];
        if (eps_[pairs_] > top + frontier_tol_ha)
            return;
        int first = pairs_ - 1;
        int end = pairs_ + 1;
        while (first > 0 && eps_[first - 1] >= top - frontier_tol_ha)
            --first;
        while (end < static_cast<int>(eps_.size()) && eps_[end] <= top + frontier_tol_ha)
            ++end;
        std::fill(occ_.begin() + first, occ_.begin() + end, 2. * (pairs_ - first) / (end - first));
    }

    // Sorted levels and positive width in the same energy unit. The two
    // spin counts are conserved separately on the common spectrum.
    static double thermal_occupations(std::span<const double> levels, double width, int beta, int alpha,
                                      std::span<double> occ, std::span<double> scratch)
    {
        if (alpha == beta)
            return channel(levels, width, beta, 2, occ);
        double entropy = channel(levels, width, alpha, 1, scratch);
        entropy += channel(levels, width, beta, 1, occ);
        for (std::size_t i = 0; i < occ.size(); ++i)
            occ[i] += scratch[i];
        return entropy;
    }

    [[nodiscard]] int active_columns() const
    {
        int active = static_cast<int>(occ_.size());
        while (active && occ_[active - 1] == 0)
            --active;
        return active;
    }

    // P is a Gram matrix. W can be indefinite and needs signed scaling.
    void density(const linalg::RealMatrix& C, linalg::RealMatrix& result, bool energy_weighted, int half_band = -1)
    {
        const int n = static_cast<int>(occ_.size());
        const int active = active_columns();
        for (int j = 0; j < active; ++j)
        {
            const double w = energy_weighted ? occ_[j] * eps_[j] : std::sqrt(occ_[j]);
            for (int i = 0; i < n; ++i)
                scaled_(i, j) = w * C(i, j);
        }
        result.resize(C.shape());
        // During SCC only entries within the overlap band are read.
        // Form lower panels with the original leading dimension, including
        // all occupied columns. Entries outside the band are unspecified.
        if (!energy_weighted && half_band >= 0 && half_band < n - 1)
        {
            constexpr int block = 128;
            for (int j = 0; j < n; j += block)
            {
                const int width = std::min(block, n - j);
                const int rows = std::min(n - j, width + half_band);
                const auto* panel = scaled_.data() + j;
                linalg::internal::gemm('N', 'T', rows, width, active, 1., panel, n, panel, n, 0., &result(j, j), n);
                for (int k = j; k < j + width; ++k)
                {
                    for (int i = k + 1; i < std::min(n, k + half_band + 1); ++i)
                        result(k, i) = result(i, k);
                }
            }
            return;
        }
        if (!energy_weighted)
        {
            linalg::internal::syrk_lower('N', n, active, 1., scaled_.data(), n, 0., result.data(), n);
            for (int j = 0; j < n; ++j)
            {
                for (int i = j + 1; i < n; ++i)
                    result(j, i) = result(i, j);
            }
            return;
        }
        linalg::internal::gemm('N', 'T', n, n, active, 1., scaled_.data(), n, C.data(), n, 0., result.data(), n);
    }

    // Alpha minus beta on the common spatial orbitals.
    [[nodiscard]] double spin_occupation(int j) const
    {
        if (!unpaired_)
            return 0.;
        if (width_ == 0.)
            return j >= pairs_ && j < pairs_ + unpaired_ ? 1. : 0.;
        return 2. * alpha_[j] - occ_[j];
    }

    [[nodiscard]] double ts_eh() const { return width_ * entropy_; }
    /// @return Electrons per orbital, both spins together.
    [[nodiscard]] const std::vector<double>& occupations() const { return occ_; }
    /// @return Electronic entropy of the last `fill` [k_B].
    [[nodiscard]] double entropy() const { return entropy_; }

    // One spin population (degeneracy 1) or two equal ones (2). The
    // sorted spectrum and positive thermal width must use the same unit.
    // Return S/kB and write the occupations to a matching output span.
    static double channel(std::span<const double> levels, double width, int count, int degeneracy,
                          std::span<double> out)
    {
        if (levels.size() != out.size() || count < 0 || count > static_cast<int>(out.size()) || !(width > 0))
            throw std::invalid_argument("Invalid Fermi channel size, count or width");
        if (count == 0 || count == static_cast<int>(out.size()))
        {
            std::ranges::fill(out, count ? degeneracy : 0);
            return 0;
        }
        constexpr auto fd = ATV::electronic::Smearing::fermi_dirac;
        // Sum deviations from integer filling so the residual retains its
        // precision even when one ulp of the total exceeds the SCC gate.
        ATV::electronic::internal::Gfn1Fermi fermi(levels.data(), static_cast<int>(levels.size()), count, width);
        for (int step = 0; step < 64; ++step)
        {
            ATV::path::internal::CompensatedSum residual{};
            double slope = 0;
            double spin_entropy = 0;
            for (std::size_t i = 0; i < levels.size(); ++i)
            {
                const double x = (levels[i] - fermi.ref) / width - fermi.mu;
                const double tail = std::abs(x) > 50 ? 0 : ATV::electronic::smear_f_spinless(std::abs(x), fd);
                out[i] = degeneracy * (x < 0 ? 1 - tail : tail);
                residual += out[i] - (i < static_cast<std::size_t>(count) ? degeneracy : 0.);
                slope += degeneracy * tail * (1 - tail);
                spin_entropy += degeneracy == 2 ? ATV::electronic::smear_entropy_band(x, 0, 1, fd)
                                                : ATV::electronic::smear_entropy_spinor(x, 0, 1, fd);
            }
            if (std::abs(residual.high) <= 1e-13)
                return spin_entropy;
            fermi.advance(residual.high, slope);
        }
        throw std::runtime_error("Fermi electron count did not converge");
    }

  private:
    std::vector<double> occ_;
    double entropy_ = 0;
    int pairs_ = 0, unpaired_ = 0;
    std::vector<double> alpha_;
    double width_;
    std::vector<double> eps_;
    linalg::RealMatrix scaled_;
};
} // namespace ATV::cpu::semiempirical::internal
