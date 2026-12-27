#pragma once

#include <cmath>
#include <cstddef>

namespace ATV::cpu::scf::internal {

// Neumaier compensation between short, independent product reductions.
// Keep the correction across blocks when integrating the XC grid.
class EnergySum {
  public:
    void add(double term) {
        const double next = sum_ + term;
        correction_ += std::abs(sum_) >= std::abs(term) ? (sum_ - next) + term
                                                        : (term - next) + sum_;
        sum_ = next;
    }

    void add_products(const double* a, const double* b, std::size_t n) {
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const double lo = (a[i] * b[i] + a[i + 1] * b[i + 1])
                              + (a[i + 2] * b[i + 2] + a[i + 3] * b[i + 3]);
            const double hi = (a[i + 4] * b[i + 4] + a[i + 5] * b[i + 5])
                              + (a[i + 6] * b[i + 6] + a[i + 7] * b[i + 7]);
            add(lo + hi);
        }
        for (; i < n; ++i)
            add(a[i] * b[i]);
    }

    double value() const { return sum_ + correction_; }

  private:
    double sum_ = 0;
    double correction_ = 0;
};

} // namespace ATV::cpu::scf::internal
