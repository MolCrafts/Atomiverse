#include "atomiverse/cpu/potentials/dihedral_spherical.h"

#include "atomiverse/core/dihedral_geom.h"
#include "atomiverse/core/periodic_torsion.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "internal/resolve_dihedrals.h"

#include <atomic>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
DihedralSpherical::DihedralSpherical(std::vector<std::vector<SphericalTerm>> terms) : terms_(std::move(terms))
{
    if (terms_.size() > std::numeric_limits<int>::max())
        throw std::length_error("DihedralSpherical: too many dihedral types");
    for (const auto& row : terms_)
    {
        for (const auto& t : row)
        {
            if (!std::isfinite(t.C))
                throw std::invalid_argument("DihedralSpherical: amplitude must be finite");
            Product product{t.C, {{{t.K, t.a, t.u}, {t.L, t.b, t.v}, {t.M, t.c, t.w}}}};
            for (auto& f : product.factors)
            {
                if (!std::isfinite(f.multiplier) || !std::isfinite(f.shift) || !std::isfinite(f.offset))
                    throw std::invalid_argument("DihedralSpherical: supply finite multipliers, shifts and offsets");
                // cos is even. The derivative m sin(m(x-s)) is also even in m.
                f.multiplier = std::abs(f.multiplier);
                if (f.multiplier <= kMaxTorsionMultiplicity && f.multiplier == std::trunc(f.multiplier))
                {
                    f.harmonic = static_cast<int>(f.multiplier);
                    const double phase = f.multiplier * f.shift;
                    if (!std::isfinite(phase))
                        throw std::invalid_argument("DihedralSpherical: phase overflow");
                    f.cosine = std::cos(phase);
                    f.sine = std::sin(phase);
                }
            }
            products_.push_back(product);
        }
        offsets_.push_back(products_.size());
    }
    if (products_.empty())
        throw std::invalid_argument("DihedralSpherical: supply at least one term");
}

void DihedralSpherical::build(const BuildContext& ctx)
{
    const auto width = ctx.frame.meta.get(kDihedralPerAtom);
    const int capacity = ctx.frame.capacity();
    if (width < 0 || (capacity && width > std::numeric_limits<int>::max() / 5 / capacity))
        throw std::length_error("DihedralSpherical: invalid dihedral capacity");
    cache_.flat.reserve(5 * width * capacity);
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), capacity);
}

namespace
{
struct AngularCoordinate
{
    double cosine{}, sine{};
    std::optional<double> radians{};

    double value()
    {
        if (!radians)
        {
            radians = std::atan2(sine, cosine);
            if (*radians < 0)
                *radians += 2 * std::numbers::pi;
        }
        return *radians;
    }
};

// For consecutive directed bonds r,s the outward arms are -r,s.
// Differentiating acos(-r.s / |r||s|) gives the two projected forces
// with common scale (dE/dθ) / |r × s|. Balance them at the vertex.
void bend(const Vec3& r, const Vec3& s, double scale, Vec3& left, Vec3& center, Vec3& right)
{
    const double dot = r.dot(s);
    const Vec3 first = (s - r * (dot / r.norm_squared())) * scale;
    const Vec3 last = (s * (dot / s.norm_squared()) - r) * scale;
    left = left + first;
    center = center - (first + last);
    right = right + last;
}
} // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity): combine all three angular derivatives in one tuple pass
void DihedralSpherical::compute(const LaunchContext& ctx)
{
    internal::resolve_dihedrals(ctx, cache_, terms_.size(), "DihedralSpherical", {}, offsets_);
    auto& frame = ctx.frame;
    const StorageReal* x = frame.span(kAtom_x);
    const StorageReal* y = frame.span(kAtom_y);
    const StorageReal* z = frame.span(kAtom_z);
    const bool gradient = ctx.forces_requested || ctx.stress_requested;
    std::atomic<bool> invalid{false};
    md::ForcePass pass(ctx);
    pass.for_each_chunk(
        static_cast<int>(cache_.flat.size() / 5), cache_.rows, md::ForcePass::kMinTermsPerThread,
        [&](int, int) { return std::pair{0, cache_.rows}; },
        [&](int chunk, int begin, int end, md::ForceRows rows) {
            double energy = 0;
            md::Voigt6 virial;
            const auto scatter = [&](int row, const Vec3& force) {
                rows.fx[row] += force.x();
                rows.fy[row] += force.y();
                rows.fz[row] += force.z();
            };
            for (int index = begin; index < end; ++index)
            {
                const auto* tuple = cache_.flat.data() + 5 * static_cast<std::size_t>(index);
                const int i = tuple[0];
                const int j = tuple[1];
                const int k = tuple[2];
                const int l = tuple[3];
                const int type = tuple[4];
                dihedral_geom::Geometry g;
                if (!dihedral_geom::fill(
                        x[i], y[i], z[i], x[j], y[j], z[j], x[k], y[k], z[k], x[l], y[l], z[l],
                        [&](double& dx, double& dy, double& dz) { frame.box.min_image(dx, dy, dz); }, g))
                {
                    invalid.store(true, std::memory_order_relaxed);
                    continue;
                }
                const Vec3 a(g.b1x, g.b1y, g.b1z);
                const Vec3 b(g.b2x, g.b2y, g.b2z);
                const Vec3 d(g.b3x, g.b3y, g.b3z);
                const double ab = 1 / (a.norm() * g.b2_len);
                const double bd = 1 / (d.norm() * g.b2_len);
                std::array<AngularCoordinate, 3> angles{
                    {{g.cos_phi, g.sin_phi}, {-a.dot(b) * ab, ab / g.n1_inv}, {-b.dot(d) * bd, bd / g.n2_inv}}};
                std::array<double, 3> derivative{};
                // O(terms) per tuple. Form products directly so a zero factor
                // can still have a nonzero derivative.
                for (auto p = offsets_[type]; p < offsets_[type + 1]; ++p)
                {
                    const auto& product = products_[p];
                    std::array<double, 3> h{};
                    std::array<double, 3> dh{};
                    for (int r = 0; r < 3; ++r)
                    {
                        const auto& f = product.factors[r];
                        auto& angle = angles[r];
                        if (f.harmonic == 0)
                        {
                            h[r] = f.offset - 1;
                        }
                        else if (f.harmonic > 0)
                        {
                            double cn = 0;
                            double sn = 0;
                            multiple_angle(f.harmonic, angle.cosine, angle.sine, cn, sn);
                            h[r] = f.offset - (cn * f.cosine + sn * f.sine);
                            if (gradient)
                                dh[r] = f.multiplier * (sn * f.cosine - cn * f.sine);
                        }
                        else
                        {
                            const double phase = f.multiplier * (angle.value() - f.shift);
                            h[r] = f.offset - std::cos(phase);
                            if (gradient)
                                dh[r] = f.multiplier * std::sin(phase);
                        }
                    }
                    energy += product.amplitude * h[0] * h[1] * h[2];
                    if (gradient)
                    {
                        derivative[0] += product.amplitude * dh[0] * h[1] * h[2];
                        derivative[1] += product.amplitude * h[0] * dh[1] * h[2];
                        derivative[2] += product.amplitude * h[0] * h[1] * dh[2];
                    }
                }
                if (!gradient)
                    continue;
                Vec3 fi;
                Vec3 fj;
                Vec3 fk;
                Vec3 fl;
                dihedral_geom::forces_from_dE_dphi(g, derivative[0], fi.x(), fi.y(), fi.z(), fj.x(), fj.y(), fj.z(),
                                                   fk.x(), fk.y(), fk.z(), fl.x(), fl.y(), fl.z());
                bend(a, b, derivative[1] * g.n1_inv, fi, fj, fk);
                bend(b, d, derivative[2] * g.n2_inv, fj, fk, fl);
                if (ctx.forces_requested)
                {
                    scatter(i, fi);
                    scatter(j, fj);
                    scatter(k, fk);
                    scatter(l, fl);
                }
                if (ctx.stress_requested)
                {
                    const Vec3 tail = fk + fl;
                    virial.add_pair(-a.x(), -a.y(), -a.z(), fi.x(), fi.y(), fi.z());
                    virial.add_pair(b.x(), b.y(), b.z(), tail.x(), tail.y(), tail.z());
                    virial.add_pair(d.x(), d.y(), d.z(), fl.x(), fl.y(), fl.z());
                }
            }
            if (!std::isfinite(energy))
                invalid.store(true, std::memory_order_relaxed);
            pass.store(chunk, energy, virial);
        });
    int bad = invalid.load(std::memory_order_relaxed) ? 1 : 0;
#ifdef ATV_HAS_MPI
    if (multi_rank_dd(ctx.runtime))
        MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, ctx.runtime.md.dd->cart_comm);
#endif
    if (bad)
        throw std::runtime_error("DihedralSpherical: require finite energies and two defined planes");
    const double energy = pass.energy();
    frame.meta.get(kEnergy) += energy;
    frame.meta.get(kEnergyDihedral) += energy;
    if (ctx.stress_requested)
        pass.virial().flush_to(frame.meta.get(kStress));
}

void DihedralSpherical::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
