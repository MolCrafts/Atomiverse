#include "atomiverse/cpu/potentials/dihedral_cosine_shift_exp.h"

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
namespace
{
// Beyond this point evaluate the normalized ratio with negative exponents only.
constexpr double scaled_shape = 40;
// For h = (1+c)/2 and x = a*h, use the cancellation-safe forms only near
// zero. At h >= 2^-6, forming 1+c amplifies absolute cosine error by at
// most 32 in relative terms. At |x| >= 2^-6, exp(x)/|expm1(x)| < 65.
constexpr double cancellation_limit = 1.0 / 64;
} // namespace

DihedralCosineShiftExp::DihedralCosineShiftExp(std::vector<double> umin, std::vector<double> phi0,
                                               std::vector<double> a)
    : umin_(std::move(umin)), phi0_(std::move(phi0)), a_(std::move(a))
{
    if (umin_.empty() || umin_.size() != phi0_.size() || umin_.size() != a_.size())
        throw std::invalid_argument("DihedralCosineShiftExp: supply matching nonempty umin, phi0 and a tables");
    coeffs_.reserve(umin_.size());
    for (std::size_t t = 0; t < umin_.size(); ++t)
    {
        if (!std::isfinite(umin_[t]) || !std::isfinite(phi0_[t]) || !std::isfinite(a_[t]))
            throw std::invalid_argument("DihedralCosineShiftExp: umin, phi0 and a must be finite");
        const double shape = std::abs(a_[t]) < std::numeric_limits<double>::epsilon() ? 0 : a_[t];
        const double denominator = shape > scaled_shape ? -std::expm1(-shape) : std::expm1(shape);
        coeffs_.push_back({std::cos(phi0_[t]), std::sin(phi0_[t]), shape, umin_[t], shape == 0 ? 1 : 1 / denominator});
    }
}

void DihedralCosineShiftExp::build(const BuildContext& ctx)
{
    const auto width = ctx.frame.meta.get(kDihedralPerAtom);
    const int capacity = ctx.frame.capacity();
    if (width < 0 || (capacity && width > std::numeric_limits<int>::max() / 5 / capacity))
        throw std::length_error("DihedralCosineShiftExp: invalid dihedral capacity");
    cache_.flat.reserve(std::size_t{5} * capacity * width);
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), capacity);
}

void DihedralCosineShiftExp::compute(const LaunchContext& ctx)
{
    internal::resolve_dihedrals(ctx, cache_, coeffs_.size(), "DihedralCosineShiftExp");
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
                if (!defined || !std::isfinite(g.cos_phi) || !std::isfinite(g.sin_phi))
                {
                    invalid.store(true, std::memory_order_relaxed);
                    continue;
                }
                const auto& coeff = coeffs_[t];
                const double c = std::clamp(g.cos_phi * coeff.cosine + g.sin_phi * coeff.sine, -1.0, 1.0);
                const double s = g.sin_phi * coeff.cosine - g.cos_phi * coeff.sine;
                // Rationalize 1+c near the energy zero and 1-c near a narrow minimum.
                const double half_cosine = 0.5 * (1 + c);
                const double h = half_cosine < cancellation_limit ? 0.5 * s * s / (1 - c) : half_cosine;
                const double a = coeff.shape;
                double value = h;
                double slope = 1;
                if (a > scaled_shape)
                {
                    // Multiply numerator and denominator by exp(-a) to avoid overflow.
                    const double gap = c > 0 ? 0.5 * s * s / (1 + c) : 0.5 * (1 - c);
                    const double scaled = std::exp(-a * gap) * coeff.inv_denominator;
                    value = scaled * -std::expm1(-a * h);
                    slope = a * scaled;
                }
                else if (a != 0)
                {
                    // Keep the derivative accurate even when expm1 rounds to -1.
                    const double exponent = a * h;
                    const bool near_zero = std::abs(exponent) < cancellation_limit;
                    const double result = near_zero ? std::expm1(exponent) : std::exp(exponent);
                    value = (near_zero ? result : result - 1) * coeff.inv_denominator;
                    slope = a * (near_zero ? result + 1 : result) * coeff.inv_denominator;
                }
                energy -= coeff.depth * value;
                if (!ctx.forces_requested && !ctx.stress_requested)
                    continue;
                const double derivative = coeff.depth * (0.5 * s * slope);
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
                dihedral_geom::forces_from_dE_dphi(g, derivative, ix, iy, iz, jx, jy, jz, kx, ky, kz, lx, ly, lz);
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
        throw std::runtime_error("DihedralCosineShiftExp: supply noncollinear bonds defining both planes");
    const double energy = pass.energy();
    f.meta.get(kEnergy) += energy;
    f.meta.get(kEnergyDihedral) += energy;
    if (ctx.stress_requested)
        pass.virial().flush_to(f.meta.get(kStress));
}

void DihedralCosineShiftExp::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
