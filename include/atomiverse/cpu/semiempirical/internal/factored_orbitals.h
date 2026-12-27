#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/linalg/matrix.h"

extern "C" {
void dpotrf_(const char*, const int*, double*, const int*, int*);
void dsygst_(const int*, const char*, const int*, double*, const int*,
             const double*, const int*, int*);
void dsyevd_(const char*, const char*, const int*, double*, const int*, double*,
             double*, const int*, int*, const int*, int*);
void dtrsm_(const char*, const char*, const char*, const char*, const int*,
            const int*, const double*, const double*, const int*, double*,
            const int*);
}

namespace ATV::cpu::semiempirical::internal {

// Factor the overlap once per geometry. Callers supply independent
// column-major orbital buffers for each spin or charge state.
class FactoredOrbitals {
  public:
    explicit FactoredOrbitals(std::size_t n) {
        if (!n || 1. + 6. * n + 2. * n * n > std::numeric_limits<int>::max())
            throw std::invalid_argument(
                "FactoredOrbitals: invalid overlap size");
        n_ = static_cast<int>(n);
        lower_.resize({n, n});
        work_.resize(1 + 6 * n + 2 * n * n);
        iwork_.resize(3 + 5 * n);
    }

    void factor(const linalg::RealMatrix& overlap) {
        if (overlap.shape() != lower_.shape())
            throw std::invalid_argument(
                "FactoredOrbitals: overlap size mismatch");
        for (std::size_t i = 0; i < overlap.size(); ++i)
            if (!std::isfinite(overlap.data()[i]))
                throw std::invalid_argument(
                    "FactoredOrbitals: nonfinite overlap");
        std::copy_n(overlap.data(), overlap.size(), lower_.data());
        int info = 0;
        dpotrf_("L", &n_, lower_.data(), &n_, &info);
        if (info)
            throw std::runtime_error(
                "FactoredOrbitals: overlap is not positive definite");
    }

    void diagonalize(linalg::RealMatrix& h, linalg::RealVector& energies) {
        if (h.shape() != lower_.shape()
            || energies.size() != static_cast<std::size_t>(n_))
            throw std::invalid_argument(
                "FactoredOrbitals: eigensystem size mismatch");
        for (std::size_t i = 0; i < h.size(); ++i)
            if (!std::isfinite(h.data()[i]))
                throw std::invalid_argument(
                    "FactoredOrbitals: nonfinite Hamiltonian");
        const int type = 1, lw = static_cast<int>(work_.size()),
                  liw = static_cast<int>(iwork_.size());
        int info = 0;
        // S = L L^T. Solve (L^-1 H L^-T) U = U eps.
        dsygst_(&type, "L", &n_, h.data(), &n_, lower_.data(), &n_, &info);
        if (info)
            throw std::runtime_error(
                "FactoredOrbitals: overlap transformation failed");
        dsyevd_("V", "L", &n_, h.data(), &n_, energies.data(), work_.data(),
                &lw, iwork_.data(), &liw, &info);
        if (info)
            throw std::runtime_error(
                "FactoredOrbitals: diagonalization failed");
        for (double e : energies)
            if (!std::isfinite(e))
                throw std::runtime_error(
                    "FactoredOrbitals: nonfinite orbital energy");
    }

    // Call once per diagonalization. Only columns [0,count) become C = L^-T U.
    void backtransform(linalg::RealMatrix& h, int count) {
        if (h.shape() != lower_.shape() || count < 0 || count > n_)
            throw std::invalid_argument(
                "FactoredOrbitals: invalid orbital dimensions");
        constexpr double one = 1.;
        dtrsm_("L", "L", "T", "N", &n_, &count, &one, lower_.data(), &n_,
               h.data(), &n_);
    }

  private:
    int n_;
    linalg::RealMatrix lower_;
    std::vector<double> work_;
    std::vector<int> iwork_;
};

} // namespace ATV::cpu::semiempirical::internal
