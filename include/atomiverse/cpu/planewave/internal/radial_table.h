#pragma once

#include "atomiverse/core/precision.h"
#include <array>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace ATV::cpu::pw::internal {

/// Lazy centered interpolation of smooth Fourier integrals on a finite mesh.
/// For j_l(qr), the integral representation with P_l(t) bounds the nth
/// q-derivative by r^n. Limit the phase increment at the outermost sample.
/// Negative nodes use parity so that zero needs no one-sided stencil.
template <std::size_t N> class RadialTable {
  public:
    using Sample = std::array<AccReal, N>;

    // A few isolated shells can require twelve quadratures per query.
    // Use direct integration until the grid can amortize several stencils.
    RadialTable(AccReal radius, Sample parity, std::size_t points)
        : scale_(points < 64 ? 0 : radius / AccReal(.09)), parity_(parity) {}

    template <class Evaluate>
    Sample lookup(AccReal q, Evaluate evaluate) {
        if (!(q >= 0) || !std::isfinite(q))
            throw std::invalid_argument("NC radial table: invalid momentum");
        const AccReal x = q * scale_;
        if (!(scale_ > 0) || !(x < 1e8))
            return evaluate(q);
        const int center = static_cast<int>(x);
        const AccReal t = x - center;
        Sample result{};
        for (int j = -5; j <= 6; ++j) {
            const int index = center + j;
            const int key = std::abs(index);
            auto it = samples_.find(key);
            if (it == samples_.end())
                it = samples_.emplace(key, evaluate(key / scale_)).first;
            AccReal weight = 1;
            for (int k = -5; k <= 6; ++k)
                if (j != k)
                    weight *= (t - k) / (j - k);
            for (std::size_t n = 0; n < N; ++n)
                result[n] += weight * it->second[n]
                             * (index < 0 ? parity_[n] : AccReal(1));
        }
        return result;
    }

  private:
    AccReal scale_;
    Sample parity_;
    std::unordered_map<int, Sample> samples_;
};

} // namespace ATV::cpu::pw::internal
