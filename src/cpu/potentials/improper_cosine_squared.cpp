#include "atomiverse/cpu/potentials/improper_cosine_squared.h"

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "internal/resolve_impropers.h"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
ImproperCosineSquared::ImproperCosineSquared(std::vector<double> K, std::vector<double> chi0)
    : k_(std::move(K)), chi0_(std::move(chi0))
{
    if (k_.empty() || k_.size() != chi0_.size())
        throw std::invalid_argument("ImproperCosineSquared: supply nonempty K and chi0 tables of equal length");
    phases_.reserve(k_.size());
    for (std::size_t t = 0; t < k_.size(); ++t)
    {
        if (!std::isfinite(k_[t]) || !std::isfinite(chi0_[t]))
            throw std::invalid_argument("ImproperCosineSquared: supply finite K and chi0");
        phases_.push_back({std::cos(chi0_[t]), std::sin(chi0_[t])});
    }
}

void ImproperCosineSquared::build(const BuildContext& ctx)
{
    const auto width = ctx.frame.meta.get(kImproperPerAtom);
    const auto capacity = ctx.frame.capacity();
    if (width < 0 || (capacity && width > std::numeric_limits<int>::max() / 5 / capacity))
        throw std::length_error("ImproperCosineSquared: invalid improper capacity");
    cache_.flat.reserve(5 * width * capacity);
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), capacity);
}

void ImproperCosineSquared::compute(const LaunchContext& ctx)
{
    internal::resolve_impropers(ctx, cache_, k_.size(), "ImproperCosineSquared");

    auto& frame = ctx.frame;
    const StorageReal* x = frame.span(kAtom_x);
    const StorageReal* y = frame.span(kAtom_y);
    const StorageReal* z = frame.span(kAtom_z);
    const auto offset = [&](int p, int origin) {
        Vec3 d{static_cast<double>(x[p]) - x[origin], static_cast<double>(y[p]) - y[origin],
               static_cast<double>(z[p]) - z[origin]};
        frame.box.min_image(d.x(), d.y(), d.z());
        return d;
    };

    const int n = static_cast<int>(cache_.flat.size() / 5);
    std::atomic<bool> invalid{false};
    md::ForcePass pass(ctx);
    pass.for_each_chunk(
        n, cache_.rows, md::ForcePass::kMinTermsPerThread, [&](int, int) { return std::pair{0, cache_.rows}; },
        [&](int chunk, int begin, int end, md::ForceRows rows) {
            double energy = 0;
            md::Voigt6 virial;
            for (std::ptrdiff_t m = begin; m < end; ++m)
            {
                const int* tuple = cache_.flat.data() + 5 * m;
                const int i = tuple[0];
                const int j = tuple[1];
                const int k = tuple[2];
                const int l = tuple[3];
                const int t = tuple[4];
                // Select both K and L around the tuple owner J before subtracting.
                const Vec3 a = offset(j, i);
                const Vec3 b = offset(l, j) - offset(k, j);
                const double aa = a.norm_squared();
                const double bb = b.norm_squared();
                const double ab = a.dot(b);
                const double norm = std::sqrt(aa) * std::sqrt(bb);
                double c = norm > 0 ? ab / norm : 0;
                if (!(norm > 0 && std::isfinite(norm) && std::abs(c) <= 1.05))
                {
                    invalid.store(true, std::memory_order_relaxed);
                    continue;
                }
                if (std::abs(c) > 1)
                    c -= std::copysign(0.001, c);
                // Unsigned θ has nonnegative sine. One pass, no inverse trig per tuple.
                const auto phase = phases_[t];
                const double q = c * phase.cosine + std::sqrt((1 - c) * (1 + c)) * phase.sine;
                const double weight = k_[t] * q;
                energy += 0.5 * weight * q;
                if (!ctx.forces_requested && !ctx.stress_requested)
                    continue;

                // Project onto the tangent of each bond. The prescribed multiplier
                // of ∇c is K q, without the energy derivative's sin(θ−δ)/sin θ.
                const double scale = weight / norm;
                const Vec3 fi = (b - a * (ab / aa)) * scale;
                const Vec3 fk = (a - b * (ab / bb)) * scale;
                if (ctx.forces_requested)
                {
                    rows.fx[i] += fi.x();
                    rows.fy[i] += fi.y();
                    rows.fz[i] += fi.z();
                    rows.fx[j] -= fi.x();
                    rows.fy[j] -= fi.y();
                    rows.fz[j] -= fi.z();
                    rows.fx[k] += fk.x();
                    rows.fy[k] += fk.y();
                    rows.fz[k] += fk.z();
                    rows.fx[l] -= fk.x();
                    rows.fy[l] -= fk.y();
                    rows.fz[l] -= fk.z();
                }
                if (ctx.stress_requested)
                {
                    virial.add_pair(-a.x(), -a.y(), -a.z(), fi.x(), fi.y(), fi.z());
                    virial.add_pair(-b.x(), -b.y(), -b.z(), fk.x(), fk.y(), fk.z());
                }
            }
            pass.store(chunk, energy, virial);
        });
    if (invalid.load(std::memory_order_relaxed))
        throw std::runtime_error("ImproperCosineSquared: supply finite, nonzero outer bonds");
    const double energy = pass.energy();
    frame.meta.get(kEnergy) += energy;
    frame.meta.get(kEnergyImproper) += energy;
    if (ctx.stress_requested)
        pass.virial().flush_to(frame.meta.get(kStress));
}

void ImproperCosineSquared::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
