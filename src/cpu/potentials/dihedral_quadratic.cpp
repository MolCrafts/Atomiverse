#include "atomiverse/cpu/potentials/dihedral_quadratic.h"
#include "internal/dihedral_tuples.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace ATV::cpu
{
namespace
{
constexpr double angle_floor = 1e-3;
constexpr double sine_floor = 1e-5;

// Near a straight bond the floor changes the cosine itself. Replace each
// |normal| by |bond| |central bond| max(sin(angle), 0.001) in both the
// normalized dot product and its Cartesian projection.
double guarded_angle(dihedral_geom::Geometry& g, double first_sq, double middle_sq, double last_sq)
{
    const auto inverse = [middle_sq](double end_sq, double x, double y, double z) {
        return 1.0 / std::sqrt(std::max(x * x + y * y + z * z, angle_floor * angle_floor * middle_sq * end_sq));
    };
    g.n1_inv = inverse(first_sq, g.n1x, g.n1y, g.n1z);
    g.n2_inv = inverse(last_sq, g.n2x, g.n2y, g.n2z);
    const double cosine = (g.n1x * g.n2x + g.n1y * g.n2y + g.n1z * g.n2z) * g.n1_inv * g.n2_inv;
    if (!(std::abs(cosine) <= 1.05))
        return std::numeric_limits<double>::quiet_NaN();
    g.cos_phi = std::clamp(cosine, -1.0, 1.0);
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
            for (int t = begin; t < end; ++t)
            {
                const auto* tuple = cache_.flat.data() + 5 * static_cast<std::ptrdiff_t>(t);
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
                const double phi = guarded ? guarded_angle(g, first, middle, last)
                                           : std::atan2(g.sin_phi == 0 ? 0.0 : g.sin_phi, g.cos_phi);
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
                // dcos/dφ cancels the signed sine denominator except at the
                // positive sine floor. No trigonometric derivative on the regular path.
                double derivative = 2 * stiffness * delta;
                if (guarded)
                {
                    const double sine = std::sin(phi);
                    derivative /= -(std::abs(sine) < sine_floor ? sine_floor : sine);
                    internal::tally_dihedral<dihedral_geom::forces_from_dV_dcos>(ctx, g, derivative, rows, virial,
                                                                                 tuple);
                    continue;
                }
                if (std::abs(g.sin_phi) < sine_floor)
                    derivative *= g.sin_phi / sine_floor;
                internal::tally_dihedral(ctx, g, derivative, rows, virial, tuple);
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
