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
        double mu =
            electronic::find_fermi_level(eps_, weights_, target, width_, fd);
        // The shared bisection stops at 1e-10 e. Refine for tight shell SCC.
        double lo = eps_.front() - 50 * width_, hi = eps_.back() + 50 * width_;
        for (int step = 0; step < 64; ++step) {
            double count = 0, slope = 0;
            entropy = 0;
            for (std::size_t i = 0; i < occ.size(); ++i) {
                const double x = (eps_[i] - mu) / width_;
                occ[i] =
                    x > 50 ? 0
                           : electronic::smear_f_band(eps_[i], mu, width_, fd);
                count += occ[i];
                slope += occ[i] * (1 - 0.5 * occ[i]);
                entropy +=
                    electronic::smear_entropy_band(eps_[i], mu, width_, fd);
            }
            if (std::abs(count - target) <= 1e-13)
                return;
            (count < target ? lo : hi) = mu;
            const double trial =
                slope > 0 ? mu + width_ * (target - count) / slope : mu;
            mu = trial > lo && trial < hi ? trial : 0.5 * (lo + hi);
        }
        throw std::runtime_error("GFN1: Fermi electron count did not converge");
    }

    // Signed column scaling works for both P and the Pulay matrix W.
    void density(const linalg::RealMatrix& C, linalg::RealMatrix& result,
                 bool energy_weighted) {
        const int n = static_cast<int>(occ.size());
        int active = n;
        while (active && occ[active - 1] == 0)
            --active;
        for (int j = 0; j < active; ++j) {
            const double w = energy_weighted ? occ[j] * eps_[j] : occ[j];
            for (int i = 0; i < n; ++i)
                scaled_(i, j) = w * C(i, j);
        }
        result.resize(C.shape());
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
