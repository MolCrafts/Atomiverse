#include "atomiverse/cpu/path/internal/rpmd_contraction.h"
#include "atomiverse/core/frame_schema.h"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace ATV::cpu::path::internal {

void RpmdContraction::validate(int physical, int contracted) {
    if (physical < 2 || contracted < 1 || contracted > physical
        || (contracted != physical && contracted % 2 == 0))
        throw std::invalid_argument(
            "Rpmd: use an odd positive contracted count below the bead count "
            "or the full count");
}

RpmdContraction::RpmdContraction(ReplicaSet& ring, int contracted)
    : ring_(ring), p_(ring.size()), m_(contracted), n_(ring.frame(0).nlocal()) {
    validate(p_, m_);
    copies_.assign(m_, ring.frame(0));
    physical_q_.resize(p_);
    physical_f_.resize(p_);
    contracted_q_.resize(m_);
    contracted_f_.resize(m_);
    slow_.resize(3ULL * p_ * n_);
    if (m_ == p_ || m_ == 1)
        return;
    projection_.resize(size_t(m_) * p_);
    expansion_.resize(projection_.size());
    for (int a = 0; a < m_; ++a)
        for (int b = 0; b < p_; ++b) {
            const double phase =
                2 * std::numbers::pi * (double(a) / m_ - double(b) / p_);
            double weight = 1;
            for (int k = 1; k <= m_ / 2; ++k)
                weight += 2 * std::cos(k * phase);
            projection_[size_t(a) * p_ + b] = weight / p_;
            expansion_[size_t(b) * m_ + a] = weight / m_;
        }
}

void RpmdContraction::project() {
    constexpr std::array keys{kAtom_x, kAtom_y, kAtom_z};
    for (int d = 0; d < 3; ++d) {
        for (int b = 0; b < p_; ++b)
            physical_q_[b][d] = ring_.frame(b).span(keys[d]).data();
        for (int a = 0; a < m_; ++a)
            contracted_q_[a][d] = copies_[a].span(keys[d]).data();
    }
    constexpr int tile = 512;
#pragma omp parallel for collapse(3) if (size_t(n_) * m_ > 16384)
    for (int a = 0; a < m_; ++a)
        for (int d = 0; d < 3; ++d)
            for (int start = 0; start < n_; start += tile) {
                auto dst = contracted_q_[a][d] + start;
                const int count = std::min(n_ - start, tile);
                if (m_ == p_) {
                    std::copy_n(physical_q_[a][d] + start, count, dst);
                    continue;
                }
                std::fill_n(dst, count, 0.);
                for (int b = 0; b < p_; ++b) {
                    const auto src = physical_q_[b][d] + start;
                    const double weight =
                        m_ == 1 ? 1. / p_ : projection_[size_t(a) * p_ + b];
#pragma omp simd
                    for (int i = 0; i < count; ++i)
                        dst[i] += weight * src[i];
                }
            }
}

void RpmdContraction::expand(bool add_fast) {
    constexpr std::array keys{kAtom_fx, kAtom_fy, kAtom_fz};
    for (int d = 0; d < 3; ++d) {
        for (int b = 0; b < p_; ++b)
            physical_f_[b][d] = ring_.frame(b).span(keys[d]).data();
        for (int a = 0; a < m_; ++a)
            contracted_f_[a][d] = copies_[a].span(keys[d]).data();
    }
    constexpr int tile = 512;
#pragma omp parallel for collapse(3) if (size_t(n_) * p_ > 16384)
    for (int b = 0; b < p_; ++b)
        for (int d = 0; d < 3; ++d)
            for (int start = 0; start < n_; start += tile) {
                auto dst = slow_.data() + (3ULL * b + d) * n_ + start;
                const int count = std::min(n_ - start, tile);
                if (m_ == p_ || m_ == 1) {
                    const auto src = contracted_f_[m_ == 1 ? 0 : b][d];
                    std::copy_n(src + start, count, dst);
                } else {
                    std::fill_n(dst, count, 0.);
                    for (int a = 0; a < m_; ++a) {
                        const auto src = contracted_f_[a][d] + start;
                        const double weight = expansion_[size_t(b) * m_ + a];
#pragma omp simd
                        for (int i = 0; i < count; ++i)
                            dst[i] += weight * src[i];
                    }
                }
                auto combined = physical_f_[b][d] + start;
                if (add_fast) {
#pragma omp simd
                    for (int i = 0; i < count; ++i)
                        combined[i] += dst[i];
                } else
                    std::copy_n(dst, count, combined);
            }
}

std::span<const double> RpmdContraction::slow_force(int bead, int axis) const {
    if (bead < 0 || bead >= p_ || axis < 0 || axis >= 3)
        throw std::out_of_range("Rpmd: invalid bead or force axis");
    return {slow_.data() + (3ULL * bead + axis) * n_, size_t(n_)};
}

} // namespace ATV::cpu::path::internal
