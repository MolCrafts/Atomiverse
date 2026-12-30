#include "atomiverse/cpu/path/internal/rpmd_modes.h"
#include "atomiverse/cpu/path/internal/pimd_modes.h"
#include <cmath>
#include <utility>

namespace ATV::cpu::path::internal
{
RpmdModes::RpmdModes(ReplicaSet& band, double omega, double time, double trap, double scale,
                     std::optional<LocalPile> pile)
    : pile_(std::move(pile)), n_(band.frame(0).nlocal()), p_(band.size()), trapped_(trap > 0)
{
    const auto mass = band.frame(0).span(kAtom_mass);
    for (int i = 0; i < n_; ++i)
        inverse_mass_.push_back(1 / (mass[i] * scale));
    if (pile_)
    {
        basis_.resize(static_cast<size_t>(p_) * p_);
        for (int b = 0; b < p_; ++b)
        {
            for (int j = 0; j < p_; ++j)
                basis_[static_cast<size_t>(b) * p_ + j] = PimdModes::basis(b, j, p_);
        }
        for (double inverse : inverse_mass_)
        {
            inverse_root_mass_.push_back(std::sqrt(inverse));
            root_mass_.push_back(1 / inverse_root_mass_.back());
        }
    }
    for (int s = 0; s < p_; ++s)
    {
        auto& f = band.frame(s);
        axes_.push_back({f.span(kAtom_x).data(), f.span(kAtom_vx).data(), f.span(kAtom_fx).data()});
        axes_.push_back({f.span(kAtom_y).data(), f.span(kAtom_vy).data(), f.span(kAtom_fy).data()});
        axes_.push_back({f.span(kAtom_z).data(), f.span(kAtom_vz).data(), f.span(kAtom_fz).data()});
    }
    q_.resize(axes_.size() * n_);
    v_.resize(q_.size());
    const int width = trapped_ ? n_ : 1;
    rows_.resize(static_cast<size_t>(p_) * width);
    for (int i = 0; i < width; ++i)
    {
        for (int j = 0; j < p_; ++j)
        {
            double w = std::hypot(omega * PimdModes::link(j, p_), std::sqrt(trap * inverse_mass_[i]));
            double c = std::cos(w * time);
            double s = std::sin(w * time);
            if (!std::isfinite(c))
                throw std::invalid_argument("Rpmd: invalid phase");
            for (int b = 0; b < p_; ++b)
            {
                double weight = PimdModes::basis(0, j, p_) * PimdModes::basis(b, j, p_);
                auto& row = rows_[static_cast<size_t>(b) * width + i];
                row.c += weight * c;
                row.d += weight * ((w != 0.0) ? s / w : time);
                row.k -= weight * w * s;
            }
        }
    }
}
// Ceriotti et al., JCP 133, 124104 (2010), Eqs. 26-36. Transform
// W = sqrt(M) C^T v so all modes use a unit mass at energy P k_B T.
// Both dense transforms cost O(N P^2). Tile over contiguous atoms and
// reuse the rotation scratch to keep both sums in double precision.
void RpmdModes::pile_half_step()
{
    if (!pile_)
        return;
    constexpr int tile = 512;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (v_.size() >= 16384)
#endif
    for (int a = 0; a < 3 * p_; ++a)
    {
        for (int start = 0; start < n_; start += tile)
        {
            const int end = std::min(start + tile, n_);
            double* out = v_.data() + static_cast<size_t>(a) * n_;
            std::fill(out + start, out + end, 0.);
            for (int b = 0; b < p_; ++b)
            {
                const double c = basis_[static_cast<size_t>(b) * p_ + a / 3];
                const auto* in = axes_[3 * b + a % 3].v;
                for (int i = start; i < end; ++i)
                    out[i] += c * in[i];
            }
            for (int i = start; i < end; ++i)
                out[i] *= root_mass_[i];
        }
    }
    pile_->half_step(v_);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (v_.size() >= 16384)
#endif
    for (int a = 0; a < 3 * p_; ++a)
    {
        for (int start = 0; start < n_; start += tile)
        {
            const int end = std::min(start + tile, n_);
            double* out = q_.data() + static_cast<size_t>(a) * n_;
            std::fill(out + start, out + end, 0.);
            for (int j = 0; j < p_; ++j)
            {
                const double c = basis_[static_cast<size_t>(a / 3) * p_ + j];
                const double* in = v_.data() + static_cast<size_t>(3 * j + a % 3) * n_;
                for (int i = start; i < end; ++i)
                    out[i] += c * in[i];
            }
            auto* velocity = axes_[a].v;
            for (int i = start; i < end; ++i)
                velocity[i] = out[i] * inverse_root_mass_[i];
        }
    }
}
void RpmdModes::kick(double half_dt)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (q_.size() >= 16384)
#endif
    for (auto x : axes_)
    {
        for (int i = 0; i < n_; ++i)
            x.v[i] += half_dt * inverse_mass_[i] * x.f[i];
    }
}
void RpmdModes::advance(double half_dt)
{
    // A pure rotation never reads the physical forces.
    if (half_dt != 0)
        kick(half_dt);
    const int width = trapped_ ? n_ : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (q_.size() >= 16384)
#endif
    for (int a = 0; a < 3 * p_; ++a)
    {
        double* q = q_.data() + static_cast<size_t>(a) * n_;
        double* v = v_.data() + static_cast<size_t>(a) * n_;
        std::fill_n(q, n_, 0.);
        std::fill_n(v, n_, 0.);
        for (int b = 0; b < p_; ++b)
        {
            auto x = axes_[3 * b + a % 3];
            const Rotation* row = rows_.data() + static_cast<size_t>((b + p_ - a / 3) % p_) * width;
#ifdef _OPENMP
#pragma omp simd
#endif
            for (int i = 0; i < n_; ++i)
            {
                auto r = row[trapped_ ? i : 0];
                double u = x.v[i];
                q[i] += r.c * x.q[i] + r.d * u;
                v[i] += r.k * x.q[i] + r.c * u;
            }
        }
    }
    for (size_t a = 0; a < axes_.size(); ++a)
    {
        std::copy_n(q_.data() + a * n_, n_, axes_[a].q);
        std::copy_n(v_.data() + a * n_, n_, axes_[a].v);
    }
}
} // namespace ATV::cpu::path::internal
