#include "atomiverse/cpu/potentials/dihedral_quadratic.h"
#include "atomiverse/cpu/frame/box_simd.h"
#include "internal/dihedral_tuples.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace ATV::cpu
{
namespace
{
constexpr double angle_floor = 1e-3;
constexpr double sine_floor = 1e-5;
// Resolving the small Cartesian components costs O(epsilon / sin²(phi))
// relative error. Switch to the cosine projection before it reaches 1e-8.
constexpr double planar_sine = 1e-3;

using Batch = xsimd::batch<double>;
constexpr int lanes = Batch::size;

// Evaluate independent torsions together. Keep scalar accumulation order for
// energy, virial and overlapping force rows, including repeated endpoints.
bool batch_torsions(const LaunchContext& ctx, const int* tuples, const StorageReal* x, const StorageReal* y,
                    const StorageReal* z, const auto& coefficients, md::ForceRows rows, double& energy,
                    md::Voigt6& virial)
{
    using Vector = std::array<Batch, 3>;
    alignas(Batch) double stiffness[lanes];
    alignas(Batch) double phase[lanes];
    int indices[4][lanes];
    for (int lane = 0; lane < lanes; ++lane)
    {
        const auto* tuple = tuples + 5 * static_cast<std::ptrdiff_t>(lane);
        const auto& coeff = coefficients[tuple[4]];
        if (coeff.stiffness == 0)
            return false;
        stiffness[lane] = coeff.stiffness;
        phase[lane] = coeff.phi0;
        for (int j = 0; j < 4; ++j)
            indices[j][lane] = tuple[j];
    }
    const auto position = [&](int j) {
        const auto ids = xsimd::batch<std::int64_t>::load_unaligned(indices[j]);
        return Vector{Batch::gather(x, ids), Batch::gather(y, ids), Batch::gather(z, ids)};
    };
    const auto bond = [&](const Vector& a, const Vector& b) {
        Vector r{b[0] - a[0], b[1] - a[1], b[2] - a[2]};
        ctx.frame.box.min_image_batch(r[0], r[1], r[2]);
        return r;
    };
    const auto dot = [](const Vector& a, const Vector& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    const auto cross = [](const Vector& a, const Vector& b) {
        return Vector{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    };
    const auto r2 = position(1);
    const auto r3 = position(2);
    const auto a = bond(position(0), r2);
    const auto b = bond(r2, r3);
    const auto c = bond(r3, position(3));
    const auto u = cross(a, b);
    const auto v = cross(b, c);
    const Batch uu = dot(u, u);
    const Batch vv = dot(v, v);
    const Batch bb = dot(b, b);
    const Batch floor = angle_floor * angle_floor * bb;
    // (u x v).b / |b| = (u.c)|b|. The common |u||v| divisor cancels
    // in atan2, and the endpoint forces need only squared normal lengths.
    const Batch length = xsimd::sqrt(bb);
    const Batch sine = dot(u, c) * length;
    const Batch cosine = dot(u, v);
    const Batch norm2 = uu * vv;
    // Keep the scalar conventions at degenerate bonds, sine floors and
    // the discontinuities of the signed angle and the one-turn correction.
    if (!xsimd::all((bb >= 1e-20) & (uu >= 1e-20) & (vv >= 1e-20) & (uu > floor * dot(a, a)) &
                    (vv > floor * dot(c, c)) & xsimd::isfinite(norm2) &
                    (sine * sine > planar_sine * planar_sine * norm2)))
        return false;
    constexpr double pi = std::numbers::pi;
    const Batch raw = xsimd::atan2(sine, cosine) - Batch::load_aligned(phase);
    if (!xsimd::all(xsimd::abs(xsimd::abs(raw) - pi) > 1e-12))
        return false;
    const Batch delta = xsimd::select(raw > pi, raw - 2 * pi, xsimd::select(raw < -pi, raw + 2 * pi, raw));
    const Batch kd = Batch::load_aligned(stiffness) * delta;
    alignas(Batch) double energies[lanes];
    (kd * delta).store_aligned(energies);
    for (double value : energies)
        energy += value;
    if (!ctx.forces_requested && !ctx.stress_requested)
        return true;

    // Same central-bond projections as forces_from_dE_dphi.
    const Batch torque = 2. * kd * length;
    const Batch left = torque / uu;
    const Batch right = -torque / vv;
    const Batch inv = 1. / bb;
    const Batch p = dot(a, b) * inv;
    const Batch q = dot(c, b) * inv;
    double* columns[] = {rows.fx, rows.fy, rows.fz};
    for (int axis = 0; axis < 3; ++axis)
    {
        const Batch first = left * u[axis];
        const Batch last = right * v[axis];
        const Batch middle = q * last - p * first;
        if (ctx.forces_requested)
        {
            alignas(Batch) double forces[4][lanes];
            first.store_aligned(forces[0]);
            (middle - first).store_aligned(forces[1]);
            (-middle - last).store_aligned(forces[2]);
            last.store_aligned(forces[3]);
            for (int lane = 0; lane < lanes; ++lane)
            {
                for (int j = 0; j < 4; ++j)
                    columns[axis][indices[j][lane]] += forces[j][lane];
            }
        }
        if (ctx.stress_requested)
        {
            for (int d = 0; d <= axis; ++d)
            {
                alignas(Batch) double values[lanes];
                (-a[d] * first - b[d] * middle + c[d] * last).store_aligned(values);
                for (double value : values)
                    virial.v[d == axis ? axis : 2 + d + axis] += value;
            }
        }
    }
    return true;
}

// Near either planar limit use the cosine gradient on both sides of the floor.
// Form the two force coefficients before subtracting the nearly parallel
// normals: dE/dn1 = D (n2 / (|n1||n2|) - cos(phi) n1 / |n1|^2), and
// likewise for n2. Cancelling sin(phi) first changes small components by
// roundoff amplified by 1/sin(phi)^2 near cis and trans.
void project_planar(const dihedral_geom::Geometry& g, double derivative, double& f1x, double& f1y, double& f1z,
                    double& f2x, double& f2y, double& f2z, double& f3x, double& f3y, double& f3z, double& f4x,
                    double& f4y, double& f4z)
{
    const double pair = derivative * g.n1_inv * g.n2_inv;
    // Squaring a rounded inverse length loses bits that survive the subtraction near cis.
    const double n1_sq = g.n1x * g.n1x + g.n1y * g.n1y + g.n1z * g.n1z;
    const double n2_sq = g.n2x * g.n2x + g.n2y * g.n2y + g.n2z * g.n2z;
    const double left = derivative * g.cos_phi * (1.0 / n1_sq);
    const double right = derivative * g.cos_phi * (1.0 / n2_sq);
    dihedral_geom::cross(g.b2x, g.b2y, g.b2z, pair * g.n2x - left * g.n1x, pair * g.n2y - left * g.n1y,
                         pair * g.n2z - left * g.n1z, f1x, f1y, f1z);
    dihedral_geom::cross(g.b2x, g.b2y, g.b2z, pair * g.n1x - right * g.n2x, pair * g.n1y - right * g.n2y,
                         pair * g.n1z - right * g.n2z, f4x, f4y, f4z);

    const double inv = 1.0 / (g.b2_len * g.b2_len);
    const double p = (g.b1x * g.b2x + g.b1y * g.b2y + g.b1z * g.b2z) * inv;
    const double q = (g.b3x * g.b2x + g.b3y * g.b2y + g.b3z * g.b2z) * inv;
    const auto balance = [p, q](double first, double last, double& second, double& third) {
        const double middle = q * last - p * first;
        second = middle - first;
        third = -middle - last;
    };
    balance(f1x, f4x, f2x, f3x);
    balance(f1y, f4y, f2y, f3y);
    balance(f1z, f4z, f2z, f3z);
}

// The same rounded angle sets the displacement and selects the sign
// of the sine denominator at the positive floor.
double cosine_angle(dihedral_geom::Geometry& g, bool guarded, double first_sq, double middle_sq, double last_sq)
{
    if (guarded)
    {
        // Near a straight bond the floor changes the cosine itself. Replace each
        // |normal| by |bond| |central bond| max(sin(angle), 0.001) in both the
        // normalized dot product and its Cartesian projection.
        const auto inverse = [middle_sq](double end_sq, double x, double y, double z) {
            return 1.0 / std::sqrt(std::max(x * x + y * y + z * z, angle_floor * angle_floor * middle_sq * end_sq));
        };
        g.n1_inv = inverse(first_sq, g.n1x, g.n1y, g.n1z);
        g.n2_inv = inverse(last_sq, g.n2x, g.n2y, g.n2z);
        const double cosine = (g.n1x * g.n2x + g.n1y * g.n2y + g.n1z * g.n2z) * g.n1_inv * g.n2_inv;
        if (!(std::abs(cosine) <= 1.05))
            return std::numeric_limits<double>::quiet_NaN();
        g.cos_phi = std::clamp(cosine, -1.0, 1.0);
    }
    const double phi = std::acos(g.cos_phi);
    return g.n1x * g.b3x + g.n1y * g.b3y + g.n1z * g.b3z < 0 ? -phi : phi;
}
} // namespace

DihedralQuadratic::DihedralQuadratic(const std::vector<double>& K, const std::vector<double>& phi0)
{
    if (K.empty() || K.size() != phi0.size())
        throw std::invalid_argument("DihedralQuadratic: supply matching nonempty K and phi0 arrays");
    coefficients_.reserve(K.size());
    for (std::size_t t = 0; t < K.size(); ++t)
    {
        if (!std::isfinite(K[t]) || K[t] < 0 || !std::isfinite(phi0[t]))
            throw std::invalid_argument("DihedralQuadratic: supply finite K >= 0 and finite phi0 in radians");
        coefficients_.push_back({K[t], phi0[t]});
    }
}

std::vector<double> DihedralQuadratic::K() const
{
    std::vector<double> values(coefficients_.size());
    std::ranges::transform(coefficients_, values.begin(), &Coefficient::stiffness);
    return values;
}

std::vector<double> DihedralQuadratic::phi0() const
{
    std::vector<double> values(coefficients_.size());
    std::ranges::transform(coefficients_, values.begin(), &Coefficient::phi0);
    return values;
}

void DihedralQuadratic::build(const BuildContext& ctx)
{
    internal::reserve_dihedrals(ctx, cache_, "DihedralQuadratic");
}

void DihedralQuadratic::compute(const LaunchContext& ctx)
{
    internal::resolve_dihedrals(ctx, cache_, coefficients_.size(), "DihedralQuadratic",
                                "supply K and phi0 for every zero-based dihedral type");
    auto& frame = ctx.frame;
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const auto image = [&](double& a, double& b, double& c) { frame.box.min_image(a, b, c); };
    std::atomic<bool> invalid{false};
    md::ForcePass forces(ctx);
    forces.for_each_chunk(
        static_cast<int>(cache_.flat.size()) / 5, cache_.rows, md::ForcePass::kMinTermsPerThread,
        [&](int, int) { return std::pair{0, cache_.rows}; },
        [&](int chunk, int begin, int end, md::ForceRows rows) {
            double energy = 0;
            md::Voigt6 virial;
            int next_batch = frame.box.is_orthorhombic() ? begin : end;
            for (int t = begin; t < end; ++t)
            {
                const auto* tuple = cache_.flat.data() + 5 * static_cast<std::ptrdiff_t>(t);
                if (t == next_batch && end - t >= lanes)
                {
                    next_batch += lanes;
                    if (batch_torsions(ctx, tuple, x.data(), y.data(), z.data(), coefficients_, rows, energy, virial))
                    {
                        t += lanes - 1;
                        continue;
                    }
                }
                const auto [stiffness, phi0] = coefficients_[tuple[4]];
                if (stiffness == 0)
                    continue;
                const int i = tuple[0];
                const int j = tuple[1];
                const int k = tuple[2];
                const int l = tuple[3];
                dihedral_geom::Geometry g;
                const bool regular = dihedral_geom::fill(x[i], y[i], z[i], x[j], y[j], z[j], x[k], y[k], z[k], x[l],
                                                         y[l], z[l], image, g);
                const double first = g.b1x * g.b1x + g.b1y * g.b1y + g.b1z * g.b1z;
                const double last = g.b3x * g.b3x + g.b3y * g.b3y + g.b3z * g.b3z;
                const double middle = g.b2x * g.b2x + g.b2y * g.b2y + g.b2z * g.b2z;
                const double scale = std::max(first * g.n1_inv * g.n1_inv, last * g.n2_inv * g.n2_inv);
                const bool guarded = !regular || angle_floor * angle_floor * middle * scale > 1;
                const bool planar = std::abs(g.sin_phi) <= planar_sine;
                const bool use_cosine = guarded || planar;
                const double phi =
                    use_cosine ? cosine_angle(g, guarded, first, middle, last) : std::atan2(g.sin_phi, g.cos_phi);
                if (!std::isfinite(phi))
                {
                    invalid.store(true, std::memory_order_relaxed);
                    continue;
                }
                double delta = phi - phi0;
                if (delta > std::numbers::pi)
                {
                    delta -= 2 * std::numbers::pi;
                }
                else if (delta < -std::numbers::pi)
                {
                    delta += 2 * std::numbers::pi;
                }
                energy += stiffness * delta * delta;
                if (!ctx.forces_requested && !ctx.stress_requested)
                    continue;
                const double derivative = 2 * stiffness * delta;
                if (!use_cosine)
                {
                    internal::tally_dihedral(ctx, g, derivative, rows, virial, tuple);
                    continue;
                }
                if (!guarded && g.sin_phi == 0)
                    continue;
                const double sine = std::sin(phi);
                const double inverse = 1.0 / (std::abs(sine) < sine_floor ? sine_floor : sine);
                // Cancel the moments of each tuple before adding its small virial.
                md::Voigt6 moment;
                if (guarded)
                {
                    internal::tally_dihedral<dihedral_geom::forces_from_dV_dcos>(ctx, g, -derivative * inverse, rows,
                                                                                 moment, tuple);
                }
                else
                {
                    internal::tally_dihedral<project_planar>(ctx, g, -derivative * inverse, rows, moment, tuple);
                }
                virial += moment;
            }
            forces.store(chunk, energy, virial);
        });
    int bad = invalid.load(std::memory_order_relaxed) ? 1 : 0;
#ifdef ATV_HAS_MPI
    if (multi_rank_dd(ctx.runtime))
        MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, ctx.runtime.md.dd->cart_comm);
#endif
    if (bad)
        throw std::runtime_error("DihedralQuadratic: check for nonfinite positions or zero-length bonds");
    const double energy = forces.energy();
    frame.meta.get(kEnergy) += energy;
    frame.meta.get(kEnergyDihedral) += energy;
    if (ctx.stress_requested)
        forces.virial().flush_to(frame.meta.get(kStress));
}

void DihedralQuadratic::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
