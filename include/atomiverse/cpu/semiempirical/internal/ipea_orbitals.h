#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/linalg/internal/blas.h"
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

// One basis, refactored for each geometry including any vertical ions. All matrices are column-major.
// GeneralizedEigenSolver factors S and recovers every orbital on every call.
// Here the occupied subspace is known only after assigning degeneracies.
class IpeaOrbitals {
  public:
    explicit IpeaOrbitals(std::size_t n) {
        if (!n || 1. + 6. * n + 2. * n * n > std::numeric_limits<int>::max())
            throw std::invalid_argument("IPEA: invalid overlap size");
        n_ = static_cast<int>(n);
        lower_.resize({n, n});
        vectors_.resize({n, n});
        energies_.resize({n});
        work_.resize(1 + 6 * n + 2 * n * n);
        iwork_.resize(3 + 5 * n);
    }

    void factor(const linalg::RealMatrix& overlap) {
        if (overlap.shape() != lower_.shape())
            throw std::invalid_argument("IPEA: overlap size mismatch");
        for (double x : overlap)
            if (!std::isfinite(x))
                throw std::invalid_argument("IPEA: nonfinite overlap");
        std::copy_n(overlap.data(), overlap.size(), lower_.data());
        int info = 0;
        dpotrf_("L", &n_, lower_.data(), &n_, &info);
        if (info)
            throw std::runtime_error("IPEA: overlap is not positive definite");

        // Measure the actual Cholesky factor, including fill-in. Only
        // exact zeros outside this band may be skipped in later solves.
        bandwidth_ = 0;
        for (int j = 0; j < n_ - bandwidth_; ++j) {
            int i = n_ - 1;
            while (i > j + bandwidth_ && lower_(i, j) == 0.)
                --i;
            bandwidth_ = i - j;
        }
    }

    void diagonalize(const linalg::RealMatrix& h) {
        if (h.shape() != lower_.shape())
            throw std::invalid_argument("IPEA: Hamiltonian size mismatch");
        for (double v : h)
            if (!std::isfinite(v))
                throw std::invalid_argument("IPEA: nonfinite Hamiltonian");
        std::copy_n(h.data(), h.size(), vectors_.data());
        const int type = 1, lw = static_cast<int>(work_.size()),
                  liw = static_cast<int>(iwork_.size());
        int info = 0;
        // S = L L^T. Solve (L^-1 H L^-T) U = U eps.
        // For narrow L, two forward solves touch only the preceding
        // bandwidth_ rows or columns of each panel. Keep LAPACK's symmetric
        // reduction when two full solves would do more work.
        if (bandwidth_ + block >= n_ / 4) {
            dsygst_(&type, "L", &n_, vectors_.data(), &n_, lower_.data(), &n_,
                    &info);
            if (info)
                throw std::runtime_error("IPEA: overlap transformation failed");
        } else {
            constexpr double one = 1.;
            // Only the lower triangle of H is authoritative.
            for (int j = 0; j < n_; ++j)
                for (int i = 0; i < j; ++i)
                    vectors_(i, j) = vectors_(j, i);
            for (int first = 0; first < n_; first += block) {
                const int rows = std::min(block, n_ - first);
                const int prev = std::min(first, bandwidth_);
                double* rhs = &vectors_(first, 0);
                if (prev)
                    linalg::internal::gemm('N', 'N', rows, n_, prev, -one,
                                           &lower_(first, first - prev), n_,
                                           rhs - prev, n_, one, rhs, n_);
                dtrsm_("L", "L", "N", "N", &rows, &n_, &one,
                       &lower_(first, first), &n_, rhs, &n_);
            }
            for (int first = 0; first < n_; first += block) {
                const int cols = std::min(block, n_ - first);
                const int prev = std::min(first, bandwidth_);
                double* rhs = &vectors_(0, first);
                if (prev)
                    linalg::internal::gemm('N', 'T', n_, cols, prev, -one,
                                           &vectors_(0, first - prev), n_,
                                           &lower_(first, first - prev), n_,
                                           one, rhs, n_);
                dtrsm_("R", "L", "T", "N", &n_, &cols, &one,
                       &lower_(first, first), &n_, rhs, &n_);
            }
        }
        dsyevd_("V", "L", &n_, vectors_.data(), &n_, energies_.data(),
                work_.data(), &lw, iwork_.data(), &liw, &info);
        if (info)
            throw std::runtime_error("IPEA: diagonalization failed");
        for (double e : energies_)
            if (!std::isfinite(e))
                throw std::runtime_error("IPEA: nonfinite orbital energy");
    }

    // Call once per diagonalization. Only columns [0,count) become C = L^-T U.
    void backtransform(int count) {
        if (count < 0 || count > n_)
            throw std::invalid_argument("IPEA: invalid orbital count");
        constexpr double one = 1.;
        // L^T C = U. Each panel depends only on the next bandwidth_
        // solved rows. Keep a single BLAS solve for dense factors.
        const int panel = bandwidth_ >= n_ / 2 ? n_ : block;
        for (int end = n_; end > 0; end -= panel) {
            const int first = std::max(0, end - panel);
            const int rows = end - first;
            const int tail = std::min(bandwidth_, n_ - end);
            double* rhs = vectors_.data() + first;
            if (tail)
                linalg::internal::gemm('T', 'N', rows, count, tail, -one,
                                       &lower_(end, first), n_,
                                       vectors_.data() + end, n_, one, rhs, n_);
            dtrsm_("L", "L", "T", "N", &rows, &count, &one,
                   &lower_(first, first), &n_, rhs, &n_);
        }
    }

    const linalg::RealMatrix& coefficients() const { return vectors_; }
    const linalg::RealVector& eigenvalues() const { return energies_; }

  private:
    static constexpr int block = 64;
    int n_, bandwidth_ = 0;
    linalg::RealMatrix lower_, vectors_;
    linalg::RealVector energies_;
    std::vector<double> work_;
    std::vector<int> iwork_;
};

} // namespace ATV::cpu::semiempirical::internal
