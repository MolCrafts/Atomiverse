#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/matrix.h"

extern "C" {
void dpotrf_(const char*, const int*, double*, const int*, int*);
void dsygst_(const int*, const char*, const int*, double*, const int*,
             const double*, const int*, int*);
void dsytrd_(const char*, const int*, double*, const int*, double*, double*,
             double*, double*, const int*, int*);
void dstedc_(const char*, const int*, double*, double*, double*, const int*,
             double*, const int*, int*, const int*, int*);
void dormtr_(const char*, const char*, const char*, const int*, const int*,
             const double*, const int*, const double*, double*, const int*,
             double*, const int*, int*);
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
        previous_.resize((n + block - 1) / block);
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

        // A distant contact can widen just one row panel. Measure each
        // panel after fill-in and skip only exact leading zeros in L.
        std::size_t entries = 0;
        for (int first = 0; first < n_; first += block) {
            const int rows = std::min(block, n_ - first);
            int j = 0;
            while (j < first
                   && std::all_of(
                       &lower_(first, j), &lower_(first, j) + rows,
                       [](double x) { return x == 0.; }))
                ++j;
            previous_[first / block] = first - j;
            entries += rows * (first - j + rows);
        }
        // Two panel solves should cost less than symmetric reduction.
        dense_ = entries >= lower_.size() / 4;
    }

    template <class Select = std::nullptr_t>
    void diagonalize(linalg::RealMatrix& h, linalg::RealVector& energies,
                     Select select = nullptr) {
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
        if (dense_) {
            dsygst_(&type, "L", &n_, h.data(), &n_, lower_.data(), &n_, &info);
            if (info)
                throw std::runtime_error(
                    "FactoredOrbitals: overlap transformation failed");
        } else {
            constexpr double one = 1.;
            // Only the lower triangle of H is authoritative.
            for (int j = 0; j < n_; ++j)
                for (int i = 0; i < j; ++i)
                    h(i, j) = h(j, i);
            for (int first = 0; first < n_; first += block) {
                const int rows = std::min(block, n_ - first);
                const int prev = previous_[first / block];
                double* rhs = &h(first, 0);
                if (prev)
                    linalg::internal::gemm('N', 'N', rows, n_, prev, -one,
                                           &lower_(first, first - prev), n_,
                                           rhs - prev, n_, one, rhs, n_);
                dtrsm_("L", "L", "N", "N", &rows, &n_, &one,
                       &lower_(first, first), &n_, rhs, &n_);
            }
            for (int first = 0; first < n_; first += block) {
                const int cols = std::min(block, n_ - first);
                const int prev = previous_[first / block];
                double* rhs = &h(0, first);
                if (prev)
                    linalg::internal::gemm(
                        'N', 'T', n_, cols, prev, -one, &h(0, first - prev), n_,
                        &lower_(first, first - prev), n_, one, rhs, n_);
                dtrsm_("R", "L", "T", "N", &n_, &cols, &one,
                       &lower_(first, first), &n_, rhs, &n_);
            }
        }
        if constexpr (std::is_same_v<Select, std::nullptr_t>) {
            dsyevd_("V", "L", &n_, h.data(), &n_, energies.data(), work_.data(),
                    &lw, iwork_.data(), &liw, &info);
        } else {
            // Split DSYEVD at the spectrum so thermal filling can select
            // exactly the contributing columns before applying Q. Reuse its
            // workspace for E, tau, tridiagonal eigenvectors and scratch.
            double* e = work_.data();
            double* tau = e + n_;
            double* z = tau + n_;
            double* scratch = z + n_ * n_;
            const int available = lw - 2 * n_ - n_ * n_;
            dsytrd_("L", &n_, h.data(), &n_, energies.data(), e, tau, scratch,
                    &available, &info);
            if (!info)
                dstedc_("I", &n_, energies.data(), e, z, &n_, scratch,
                        &available, iwork_.data(), &liw, &info);
            if (info)
                throw std::runtime_error(
                    "FactoredOrbitals: tridiagonal solve failed");
            for (double value : energies)
                if (!std::isfinite(value))
                    throw std::runtime_error(
                        "FactoredOrbitals: nonfinite orbital energy");
            const int count = select(energies);
            if (count < 0 || count > n_)
                throw std::invalid_argument(
                    "FactoredOrbitals: invalid orbital count");
            dormtr_("L", "L", "N", &n_, &count, h.data(), &n_, tau, z, &n_,
                    scratch, &available, &info);
            if (info)
                throw std::runtime_error(
                    "FactoredOrbitals: orbital transformation failed");
            std::copy_n(z, count * n_, h.data());
            return;
        }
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
        // Solve L^T C = U backwards. Scatter each solved panel into
        // the same preceding rows that its forward solve read.
        for (int end = n_; end > 0;) {
            const int first = dense_ ? 0 : (end - 1) / block * block;
            const int rows = end - first;
            const int prev = previous_[first / block];
            double* rhs = h.data() + first;
            dtrsm_("L", "L", "T", "N", &rows, &count, &one,
                   &lower_(first, first), &n_, rhs, &n_);
            if (prev)
                linalg::internal::gemm('T', 'N', prev, count, rows, -one,
                                       &lower_(first, first - prev), n_, rhs,
                                       n_, one, rhs - prev, n_);
            end = first;
        }
    }

  private:
    static constexpr int block = 64;
    int n_;
    bool dense_ = true;
    std::vector<int> previous_;
    linalg::RealMatrix lower_;
    std::vector<double> work_;
    std::vector<int> iwork_;
};

} // namespace ATV::cpu::semiempirical::internal
