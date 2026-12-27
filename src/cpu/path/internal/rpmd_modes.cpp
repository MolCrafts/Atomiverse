#include "atomiverse/cpu/path/internal/rpmd_modes.h"
#include "atomiverse/cpu/path/internal/pimd_modes.h"
#include <cmath>
#include <unordered_map>

namespace ATV::cpu::path::internal {
RpmdModes::RpmdModes(ReplicaSet& band, double omega, double time, double trap,
                     double scale)
    : n_(band.frame(0).nlocal()), p_(band.size()), trapped_(trap > 0) {
    const auto mass = band.frame(0).span(kAtom_mass);
    for (int i = 0; i < n_; ++i)
        inverse_mass_.push_back(1 / (mass[i] * scale));
    for (int s = 0; s < p_; ++s) {
        auto& f = band.frame(s);
        axes_.push_back({f.span(kAtom_x).data(), f.span(kAtom_vx).data(),
                         f.span(kAtom_fx).data()});
        axes_.push_back({f.span(kAtom_y).data(), f.span(kAtom_vy).data(),
                         f.span(kAtom_fy).data()});
        axes_.push_back({f.span(kAtom_z).data(), f.span(kAtom_vz).data(),
                         f.span(kAtom_fz).data()});
    }
    q_.resize(axes_.size() * n_);
    v_.resize(q_.size());
    const int width = trapped_ ? n_ : 1;
    rows_.resize(size_t(p_) * width);
    // Only the frequency depends on mass. Accumulate one rotation per
    // distinct mass, sharing the cyclic basis across all of them.
    std::unordered_map<double, int> first;
    std::vector<int> source(width);
    for (int i = 0; i < width; ++i)
        source[i] = first.try_emplace(mass[i], i).first->second;
    std::vector<double> weights(p_);
    for (int j = 0; j < p_; ++j) {
        const double link = omega * PimdModes::link(j, p_);
        const double origin = PimdModes::basis(0, j, p_);
        for (int b = 0; b < p_; ++b)
            weights[b] = origin * PimdModes::basis(b, j, p_);
        for (const auto& [m, i] : first) {
            double w = std::hypot(link, std::sqrt(trap * inverse_mass_[i]));
            double c = std::cos(w * time), s = std::sin(w * time);
            if (!std::isfinite(c))
                throw std::invalid_argument("Rpmd: invalid phase");
            for (int b = 0; b < p_; ++b) {
                double weight = weights[b];
                auto& row = rows_[size_t(b) * width + i];
                row.c += weight * c;
                row.d += weight * (w ? s / w : time);
                row.k -= weight * w * s;
            }
        }
    }
    // Expand at setup so advance still reads contiguous atoms.
    if (first.size() < source.size())
        for (int b = 0; b < p_; ++b) {
            auto* row = rows_.data() + size_t(b) * width;
            for (int i = 0; i < width; ++i)
                row[i] = row[source[i]];
        }
}
void RpmdModes::advance(double half_dt) {
    // Kick each input once, without reading physical forces for pure rotations.
    if (half_dt != 0)
        for (auto x : axes_)
            for (int i = 0; i < n_; ++i)
                x.v[i] += half_dt * inverse_mass_[i] * x.f[i];
    const int width = trapped_ ? n_ : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (q_.size() >= 16384)
#endif
    for (int a = 0; a < 3 * p_; ++a) {
        double* q = q_.data() + size_t(a) * n_;
        double* v = v_.data() + size_t(a) * n_;
        std::fill_n(q, n_, 0.);
        std::fill_n(v, n_, 0.);
        for (int b = 0; b < p_; ++b) {
            auto x = axes_[3 * b + a % 3];
            const Rotation* row =
                rows_.data() + size_t((b + p_ - a / 3) % p_) * width;
#ifdef _OPENMP
#pragma omp simd
#endif
            for (int i = 0; i < n_; ++i) {
                auto r = row[trapped_ ? i : 0];
                double u = x.v[i];
                q[i] += r.c * x.q[i] + r.d * u;
                v[i] += r.k * x.q[i] + r.c * u;
            }
        }
    }
    for (size_t a = 0; a < axes_.size(); ++a) {
        std::copy_n(q_.data() + a * n_, n_, axes_[a].q);
        std::copy_n(v_.data() + a * n_, n_, axes_[a].v);
    }
}
} // namespace ATV::cpu::path::internal
