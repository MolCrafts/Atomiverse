/// @file cpu/semiempirical/internal/gfn1_filling.h
/// @brief Restricted GFN1 occupations and density contractions.
#pragma once

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/electronic/smearing.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::semiempirical::internal {

class Gfn1Filling {
  public:
    static void validate_temperature(double kelvin) {
        if (!std::isfinite(kelvin) || kelvin < 0)
            throw std::invalid_argument(
                "GFN1: electronic temperature must be finite and nonnegative");
    }

    Gfn1Filling(int orbitals, int pairs, double kelvin)
        : pairs_(pairs),
          width_(kelvin > 0.1
                     ? kelvin * units::kB_ev_per_k * units::kEvInHartree
                     : 0) {
        validate_temperature(kelvin);
        if (orbitals <= 0 || pairs < 0 || pairs > orbitals)
            throw std::invalid_argument(
                "GFN1: electron count outside orbital capacity");
        weights_.assign(orbitals, 1.);
        eps_.resize(orbitals);
        occ.assign(orbitals, 0.);
        std::fill_n(occ.begin(), pairs, 2.);
        scaled_.resize({occ.size(), occ.size()});
    }

    // Sorted orbital energies [Eh]. Entropy includes both spins in units of kB.
    void fill(const linalg::RealVector& spectrum) {
        if (spectrum.size() != occ.size())
            throw std::invalid_argument("GFN1: spectrum size mismatch");
        for (std::size_t i = 0; i < occ.size(); ++i) {
            if (!std::isfinite(spectrum[i])
                || (i && spectrum[i] < spectrum[i - 1]))
                throw std::invalid_argument(
                    "GFN1: expected a finite sorted spectrum");
            eps_[i] = spectrum[i];
        }
        if (width_ == 0 || pairs_ == 0
            || pairs_ == static_cast<int>(occ.size()))
            return;
        constexpr auto fd = electronic::Smearing::fermi_dirac;
        const double target = 2. * pairs_;
        // Refine the shared bisection in units of kT relative to the HOMO.
        // Sum deviations from integer filling so the residual retains its
        // precision even when one ulp of the total exceeds the SCC gate.
        const double ref = eps_[pairs_ - 1];
        double mu =
            (electronic::find_fermi_level(eps_, weights_, target, width_, fd)
             - ref)
            / width_;
        double lo = (eps_.front() - ref) / width_ - 50;
        double hi = (eps_.back() - ref) / width_ + 50;
        for (int step = 0; step < 64; ++step) {
            long double residual = 0;
            double slope = 0;
            entropy = 0;
            for (std::size_t i = 0; i < occ.size(); ++i) {
                const double x = (eps_[i] - ref) / width_ - mu;
                const double tail =
                    std::abs(x) > 50
                        ? 0
                        : electronic::smear_f_spinless(std::abs(x), fd);
                occ[i] = 2 * (x < 0 ? 1 - tail : tail);
                residual +=
                    occ[i] - (i < static_cast<std::size_t>(pairs_) ? 2. : 0.);
                slope += 2 * tail * (1 - tail);
                entropy += electronic::smear_entropy_band(x, 0, 1, fd);
            }
            if (std::abs(residual) <= 1e-13)
                return;
            (residual < 0 ? lo : hi) = mu;
            const double trial =
                slope > 0 ? mu - static_cast<double>(residual) / slope : mu;
            mu = trial > lo && trial < hi ? trial : 0.5 * (lo + hi);
        }
        throw std::runtime_error("GFN1: Fermi electron count did not converge");
    }

    int active_columns() const {
        int active = static_cast<int>(occ.size());
        while (active && occ[active - 1] == 0)
            --active;
        return active;
    }

    // P is a Gram matrix. W can be indefinite and needs signed scaling.
    void density(const linalg::RealMatrix& C, linalg::RealMatrix& result,
                 bool energy_weighted) {
        const int n = static_cast<int>(occ.size());
        const int active = active_columns();
        for (int j = 0; j < active; ++j) {
            const double w =
                energy_weighted ? occ[j] * eps_[j] : std::sqrt(occ[j]);
            for (int i = 0; i < n; ++i)
                scaled_(i, j) = w * C(i, j);
        }
        result.resize(C.shape());
        if (!energy_weighted) {
            linalg::internal::syrk_lower('N', n, active, 1., scaled_.data(), n,
                                         0., result.data(), n);
            for (int j = 0; j < n; ++j)
                for (int i = j + 1; i < n; ++i)
                    result(j, i) = result(i, j);
            return;
        }
        linalg::internal::gemm('N', 'T', n, n, active, 1., scaled_.data(), n,
                               C.data(), n, 0., result.data(), n);
    }

    double ts_eh() const { return width_ * entropy; }
    std::vector<double> occ;
    double entropy = 0;

  private:
    int pairs_;
    double width_;
    std::vector<double> weights_, eps_;
    linalg::RealMatrix scaled_;
};
} // namespace ATV::cpu::semiempirical::internal
