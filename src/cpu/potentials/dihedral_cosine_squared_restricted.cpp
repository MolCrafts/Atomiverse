#include "atomiverse/cpu/potentials/dihedral_cosine_squared_restricted.h"

#include "atomiverse/core/dihedral_geom.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "internal/resolve_dihedrals.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
DihedralCosineSquaredRestricted::DihedralCosineSquaredRestricted(std::vector<double> K, std::vector<double> phi0)
    : k_(std::move(K)), phi0_(std::move(phi0))
{
    if (k_.empty() || k_.size() != phi0_.size())
        throw std::invalid_argument("DihedralCosineSquaredRestricted: supply matching nonempty K and phi0 tables");
    cos0_.reserve(k_.size());
    for (std::size_t t = 0; t < k_.size(); ++t)
    {
        if (!std::isfinite(k_[t]) || !std::isfinite(phi0_[t]))
            throw std::invalid_argument("DihedralCosineSquaredRestricted: K and phi0 must be finite");
        cos0_.push_back(std::cos(phi0_[t]));
    }
}

void DihedralCosineSquaredRestricted::build(const BuildContext& ctx)
{
    const auto width = ctx.frame.meta.get(kDihedralPerAtom);
    const int capacity = ctx.frame.capacity();
    if (width < 0 || (capacity && width > std::numeric_limits<int>::max() / 5 / capacity))
        throw std::length_error("DihedralCosineSquaredRestricted: invalid dihedral capacity");
    cache_.flat.reserve(5 * width * capacity);
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), capacity);
}

namespace
{
// |normal| = |outer bond| |central bond| sin(theta). The same bounded
// inverse lengths enter both the cosine and its Cartesian force map.
bool bound_normals(dihedral_geom::Geometry& g)
{
    const double scale = 1e-6 * g.b2_len * g.b2_len;
    const double lo1 = scale * (g.b1x * g.b1x + g.b1y * g.b1y + g.b1z * g.b1z);
    const double lo2 = scale * (g.b3x * g.b3x + g.b3y * g.b3y + g.b3z * g.b3z);
    if (lo1 * g.n1_inv * g.n1_inv <= 1 && lo2 * g.n2_inv * g.n2_inv <= 1)
        return false;
    g.n1_inv = std::min(g.n1_inv, 1 / std::sqrt(lo1));
    g.n2_inv = std::min(g.n2_inv, 1 / std::sqrt(lo2));
    g.cos_phi = (g.n1x * g.n2x + g.n1y * g.n2y + g.n1z * g.n2z) * g.n1_inv * g.n2_inv;
    return true;
}
} // namespace

void DihedralCosineSquaredRestricted::compute(const LaunchContext& ctx)
{
    internal::resolve_dihedrals(ctx, cache_, k_.size(), "DihedralCosineSquaredRestricted");
    auto& f = ctx.frame;
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);
    std::atomic<bool> invalid{false};
    md::ForcePass pass(ctx);
    pass.for_each_chunk(
        static_cast<int>(cache_.flat.size() / 5), cache_.rows, md::ForcePass::kMinTermsPerThread,
        [&](int, int) { return std::pair{0, cache_.rows}; },
        [&](int chunk, int begin, int end, md::ForceRows rows) {
            double energy = 0;
            md::Voigt6 virial;
            const auto scatter = [&](int row, double fx, double fy, double fz) {
                rows.fx[row] += fx;
                rows.fy[row] += fy;
                rows.fz[row] += fz;
            };
            for (int m = begin; m < end; ++m)
            {
                const auto* tuple = cache_.flat.data() + 5 * static_cast<std::size_t>(m);
                const int i = tuple[0];
                const int j = tuple[1];
                const int k = tuple[2];
                const int l = tuple[3];
                const int t = tuple[4];
                dihedral_geom::Geometry g;
                const bool defined = dihedral_geom::fill(
                    x[i], y[i], z[i], x[j], y[j], z[j], x[k], y[k], z[k], x[l], y[l], z[l],
                    [&](double& dx, double& dy, double& dz) { f.box.min_image(dx, dy, dz); }, g);
                const bool bounded = defined && bound_normals(g);
                // Away from the angle floor sin² avoids cancellation near cis and trans.
                const double c = g.cos_phi;
                const double q = bounded ? 1 - c * c : g.sin_phi * g.sin_phi;
                if (!(q > 0) || !std::isfinite(q))
                {
                    invalid.store(true, std::memory_order_relaxed);
                    continue;
                }
                const double delta = c - cos0_[t];
                const double inv = 1 / q;
                const double factor = k_[t] * delta * inv;
                energy += factor * delta;
                if (!ctx.forces_requested && !ctx.stress_requested)
                    continue;
                // dU/dc = 2K(c-p)(1-cp)/q², including the derivative of 1/q.
                const double derivative = 2 * factor * (1 - c * cos0_[t]) * inv;
                double ix = 0;
                double iy = 0;
                double iz = 0;
                double jx = 0;
                double jy = 0;
                double jz = 0;
                double kx = 0;
                double ky = 0;
                double kz = 0;
                double lx = 0;
                double ly = 0;
                double lz = 0;
                if (bounded)
                {
                    dihedral_geom::forces_from_dV_dcos(g, derivative, ix, iy, iz, jx, jy, jz, kx, ky, kz, lx, ly, lz);
                }
                else
                {
                    dihedral_geom::forces_from_dE_dphi(g, -g.sin_phi * derivative, ix, iy, iz, jx, jy, jz, kx, ky, kz,
                                                       lx, ly, lz);
                }
                if (ctx.forces_requested)
                {
                    scatter(i, ix, iy, iz);
                    scatter(j, jx, jy, jz);
                    scatter(k, kx, ky, kz);
                    scatter(l, lx, ly, lz);
                }
                if (ctx.stress_requested)
                {
                    virial.add_pair(-g.b1x, -g.b1y, -g.b1z, ix, iy, iz);
                    virial.add_pair(g.b2x, g.b2y, g.b2z, kx + lx, ky + ly, kz + lz);
                    virial.add_pair(g.b3x, g.b3y, g.b3z, lx, ly, lz);
                }
            }
            pass.store(chunk, energy, virial);
        });
    int bad = invalid.load(std::memory_order_relaxed) ? 1 : 0;
#ifdef ATV_HAS_MPI
    if (multi_rank_dd(ctx.runtime))
        MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, ctx.runtime.md.dd->cart_comm);
#endif
    if (bad)
        throw std::runtime_error("DihedralCosineSquaredRestricted: avoid undefined planes and singular torsions");
    const double energy = pass.energy();
    f.meta.get(kEnergy) += energy;
    f.meta.get(kEnergyDihedral) += energy;
    if (ctx.stress_requested)
        pass.virial().flush_to(f.meta.get(kStress));
}

void DihedralCosineSquaredRestricted::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
