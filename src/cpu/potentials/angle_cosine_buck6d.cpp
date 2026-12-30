/// @brief MOF-FF periodic angle with damped exponential-6 endpoints.
#include "atomiverse/cpu/potentials/angle_cosine_buck6d.h"
#include "atomiverse/cpu/potentials/internal/angle_loop.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu
{
// Return U and G = −r dU/dr. Write the damped attraction as C r⁸/(r¹⁴ + D)
// at short range to avoid divergent intermediate inverse powers.
std::pair<double, double> AngleCosineBuck6D::Endpoint::radial(double r2) const
{
    const double r = std::sqrt(r2);
    const double p = a * std::exp(-kappa * r);
    double attraction = 0;
    double fraction = 0;
    if (c != 0)
    {
        if (damping > 0 && r2 < 1)
        {
            const double r4 = r2 * r2;
            const double r8 = r4 * r4;
            const double denominator = r8 * r4 * r2 + damping;
            attraction = c * r8 / denominator;
            fraction = damping / denominator;
        }
        else
        {
            const double q = 1 / r2;
            const double q6 = q * q * q;
            const double z = damping == 0 ? 0 : damping * q6 * q6 * q;
            const double w = 1 / (1 + z);
            attraction = c * q6 * w;
            fraction = z * w;
        }
    }
    const double u = p - attraction;
    const double g = kappa * r * p - attraction * (6 - 14 * fraction);
    if (r > start && inverse_width > 0)
    {
        const double x = (r - start) * inverse_width;
        const double y = 1 - x;
        const double s = y * y * y * (1 + x * (3 + 6 * x));
        const double ds = -30 * x * x * y * y * inverse_width;
        // The angle convention prescribes GS + U S' even though this is
        // not the conservative scaled force of the switched potential.
        return {u * s, g * s + u * ds};
    }
    return {u - offset, g};
}

AngleCosineBuck6D::AngleCosineBuck6D(std::vector<double> K, std::vector<int> n, std::vector<double> phase,
                                     TypePairs coeffs, double smooth, bool energy_shift)
    : k_(std::move(K)), n_(std::move(n)), phase_(std::move(phase)), coeffs_(std::move(coeffs)), smooth_(smooth),
      shift_(energy_shift)
{
    if (k_.empty() || k_.size() != n_.size() || k_.size() != phase_.size())
        throw std::invalid_argument("AngleCosineBuck6D: supply matching nonempty K, n and phase tables");
    for (std::size_t i = 0; i < k_.size(); ++i)
    {
        if (n_[i] < 1 || !std::isfinite(k_[i] * n_[i]) || !std::isfinite(phase_[i]))
            throw std::invalid_argument("AngleCosineBuck6D: require finite K and phase and positive n");
        rotation_.emplace_back(std::cos(phase_[i]), -std::sin(phase_[i]));
    }
    if (!(smooth >= 0 && smooth <= 1))
        throw std::invalid_argument("AngleCosineBuck6D: smooth must be in [0,1]");
    for (const auto& [key, row] : coeffs_)
    {
        const auto [i, j] = key;
        if (i < 0 || j < 0 || (i != j && coeffs_.contains({j, i})))
            throw std::invalid_argument("AngleCosineBuck6D: supply unique unordered nonnegative type pairs");
        width_ = std::max(width_, static_cast<std::size_t>(std::max(i, j)) + 1);
    }
    if (!width_ || width_ > table_.max_size() / width_ || coeffs_.size() != width_ * (width_ + 1) / 2)
        throw std::invalid_argument("AngleCosineBuck6D: supply every atom type pair from zero");
    table_.resize(width_ * width_);
    for (const auto& [key, row] : coeffs_)
    {
        const auto [i, j] = key;
        const auto [a, kappa, c, d, rc] = row;
        if (!std::ranges::all_of(row, [](double x) { return std::isfinite(x); }) || kappa <= 0 || d < 0 || rc <= 0 ||
            !std::isnormal(rc * rc) || !std::isfinite(kappa * rc))
        {
            throw std::invalid_argument(
                "AngleCosineBuck6D: require finite rows with positive kappa and cutoff, D >= 0");
        }
        const double start = smooth * rc;
        Endpoint e{a, kappa, c, d, rc * rc, start, 0, 0};
        if (smooth < 1)
        {
            if (start == rc)
                throw std::invalid_argument("AngleCosineBuck6D: switch width must be representable");
            e.inverse_width = 1 / (rc - start);
        }
        else if (shift_)
        {
            e.offset = e.radial(e.cutoff_sq).first;
        }
        if (!std::isfinite(e.offset) || !std::isfinite(e.inverse_width))
            throw std::invalid_argument("AngleCosineBuck6D: unrepresentable switch or offset");
        table_[i * width_ + j] = table_[j * width_ + i] = e;
        cutoff_ = std::max(cutoff_, rc);
    }
}

std::span<const GhostField> AngleCosineBuck6D::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_tag, "AngleCosineBuck6D"),
                                          GhostField::read_stable(kAtom_type, "AngleCosineBuck6D")};
    return fields;
}

void AngleCosineBuck6D::build(const BuildContext& ctx)
{
    const auto capacity = static_cast<std::size_t>(ctx.frame.capacity()) * ctx.frame.meta.get(kAnglePerAtom);
    cache_.flat.reserve(4 * capacity);
    candidate_.resize(capacity);
    list_ = nullptr;
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void AngleCosineBuck6D::destroy(const DestroyContext& /*ctx*/)
{
    cache_.clear();
    candidate_.clear();
    list_ = nullptr;
}

void AngleCosineBuck6D::compute(const LaunchContext& ctx)
{
    const auto& f = ctx.frame;
    const auto& list = md::PairLoop::covering_list(ctx, cutoff_ * cutoff_, "AngleCosineBuck6D");
    const bool refresh = list_ != &list || version_ != list.version || cache_.stale(ctx);
    if (!f.has("atoms", kAtom_type.key))
        throw std::runtime_error("AngleCosineBuck6D: supply atoms.type_id");
    const auto types = f.span(kAtom_type);
    for (int i = 0; i < f.nlocal(); ++i)
    {
        if (static_cast<std::size_t>(types[i]) >= width_)
            throw std::runtime_error("AngleCosineBuck6D: supply coefficients for every atoms.type_id");
    }
    const auto bend = [&]<bool Gradient>(int type, double c) {
        const int m = n_[type];
        const double s = std::sqrt(1 - c * c);
        auto [real, imag] = rotation_[type];
        // Rotate exp(−iφ) by (c + i sin θ)^n. Bound recurrence cost and
        // roundoff for large multiplicities by using the phase directly.
        if (m <= 8)
        {
            for (int j = 0; j < m; ++j)
            {
                const double next = real * c - imag * s;
                imag = imag * c + real * s;
                real = next;
            }
        }
        else
        {
            const double t = m * std::acos(c) - phase_[type];
            real = std::cos(t);
            imag = std::sin(t);
        }
        // Half the squared chord avoids cancellation at a bend minimum.
        const double energy = real < 0 ? 0.5 * ((1 + real) * (1 + real) + imag * imag) : 1 + real;
        return std::pair{k_[type] * energy, Gradient ? k_[type] * m * imag / std::max(s, 0.001) : 0.};
    };
    const auto tags = f.span(kAtom_tag);
    // Match image rows by tag before ordinary pair exclusions. Each angle
    // keeps its own bit, even when several centres share the same endpoints.
    const auto listed = [&](int i, int k) {
        const int end = list.firstneigh[i] + list.numneigh[i];
        for (int j = list.firstneigh[i]; j < end; ++j)
        {
            if (tags[list.neighbors[j]] == tags[k])
                return true;
        }
        return false;
    };
    std::atomic<bool> invalid{false};
    const auto endpoint = [&]<bool Force, bool Virial>(std::ptrdiff_t t, int i, int k, const double* u, const double* v,
                                                       md::ForceRows rows, md::Voigt6& virial) {
        if (refresh)
            candidate_[t] = i == k || listed(i, k) || listed(k, i);
        if (!candidate_[t])
            return 0.;
        const auto& e = table_[types[i] * width_ + types[k]];
        const double dx = u[0] - v[0];
        const double dy = u[1] - v[1];
        const double dz = u[2] - v[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 >= e.cutoff_sq || (e.a == 0 && e.c == 0))
            return 0.;
        if (!(r2 > 0))
        {
            invalid.store(true, std::memory_order_relaxed);
            return 0.;
        }
        const auto [energy, g] = e.radial(r2);
        if constexpr (Force || Virial)
        {
            const double scale = g / r2;
            const double hx = scale * dx;
            const double hy = scale * dy;
            const double hz = scale * dz;
            if constexpr (Force)
            {
                rows.fx[i] += hx;
                rows.fy[i] += hy;
                rows.fz[i] += hz;
                rows.fx[k] -= hx;
                rows.fy[k] -= hy;
                rows.fz[k] -= hz;
            }
            if constexpr (Virial)
                virial.add_pair(dx, dy, dz, hx, hy, hz);
        }
        return energy;
    };
    internal::angle_loop(ctx, cache_, k_.size(), "AngleCosineBuck6D", bend, endpoint);
    if (invalid.load(std::memory_order_relaxed))
        throw std::runtime_error("AngleCosineBuck6D: coincident active endpoints");
    list_ = &list;
    version_ = list.version;
}
} // namespace ATV::cpu
