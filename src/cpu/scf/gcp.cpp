#include "atomiverse/cpu/scf/gcp.h"

#include "atomiverse/core/dispersion/dftd3_tables.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/scf/internal/gcp_parameters.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace ATV::cpu::scf
{
namespace
{
using Moments = std::array<double, 8>;

// Coefficient of u^(n+m-b) v^b in (u+v)^n (u-v)^m.
constexpr auto expansions()
{
    std::array<std::array<Moments, 4>, 4> result{};
    for (int n = 1; n <= 3; ++n)
    {
        for (int m = n; m <= 3; ++m)
        {
            auto& c = result[n][m];
            c[0] = 1;
            for (int k = 1; k <= n + m; ++k)
            {
                for (int b = k; b > 0; --b)
                    c[b] += (k <= n ? 1 : -1) * c[b - 1];
            }
        }
    }
    return result;
}

// B_b = integral from -1 to 1 of v^b exp(-q v). Integration by parts
// loses precision near equal exponents. There integrate the Taylor series
// instead, retaining just even powers of v (all terms have the same sign).
Moments angular(double q, int order)
{
    Moments values{};
    if (std::abs(q) < 2)
    {
        double term = 2;
        for (int k = 0; k <= 24; ++k)
        {
            for (int b = k % 2; b <= order; b += 2)
                values[b] += term / (k + b + 1);
            term *= -q / (k + 1);
            if (std::abs(term) < 1e-17)
                break;
        }
        return values;
    }
    const double pos = std::exp(q);
    const double neg = 1 / pos;
    values[0] = (pos - neg) / q;
    for (int b = 1; b <= order; ++b)
        values[b] = (b * values[b - 1] + (b % 2 == 0 ? pos : -pos) - neg) / q;
    return values;
}

struct PairData
{
    double mean, difference, normalization, inverse_radius;
    double forward, reverse, acceptor_i, acceptor_j;
    int n, m;
};

constexpr double noise = std::numeric_limits<double>::epsilon();

struct Fit
{
    double alpha, beta;
    // A surviving pair needs sqrt(S) >= noise and at least one acceptor
    // with weight * exp(-alpha R^beta) >= noise * sqrt(S). Since v >= 1/2
    // for nonzero weights, weight <= sqrt(2). Round R² outward in Bohr².
    const double screen_squared =
        std::ceil(std::pow(std::log(std::numbers::sqrt2 / (noise * noise)) / alpha, 2 / beta));
    std::array<PairData, 36 * 37 / 2> pairs{};

    explicit Fit(bool damped) : alpha(damped ? .27649 : 1.1549), beta(damped ? 1.956 : 1.1763)
    {
        const double sigma = damped ? 1 : .1290;
        const double eta = damped ? 1.32492 : 1.1526;
        struct Orbital
        {
            int n;
            double exponent, normalization, missing, weight;
        };
        std::array<Orbital, 37> atoms{};
        for (int z = 1; z <= 36; ++z)
        {
            const auto& e = internal::kGcpElements[z - 1];
            const int n = z <= 2 ? 1 : z <= 10 ? 2 : 3;
            const double exponent = eta * (e.zs + e.zp + e.zd) / (z <= 2 ? 1 : e.zd > 0 ? 3 : 2);
            const double v = (damped ? e.pbeh_count : e.hf_count) - 0.5 * z;
            const double norm = std::pow(2 * exponent, n + .5) / std::sqrt(std::tgamma(2 * n + 1));
            atoms[z] = {n, exponent, norm, damped ? e.pbeh_missing : e.hf_missing, v >= .5 ? 1 / std::sqrt(v) : 0};
        }
        for (int j = 1, k = 0; j <= 36; ++j)
        {
            for (int i = 1; i <= j; ++i, ++k)
            {
                const auto& a = atoms[i];
                const auto& b = atoms[j];
                // Both directed contributions share the same overlap. The
                // radius conversion is part of the original fit (Å/Bohr).
                pairs[k] = {.5 * (a.exponent + b.exponent),
                            .5 * (a.exponent - b.exponent),
                            .5 * a.normalization * b.normalization,
                            damped ? .5291772083 / dispersion::tables::kR0abTri[k] : 0,
                            sigma * a.missing * b.weight,
                            sigma * b.missing * a.weight,
                            a.weight,
                            b.weight,
                            a.n,
                            b.n};
            }
        }
    }
};

const Fit& parameters(GCP::Method method)
{
    static const Fit hf(false);
    static const Fit pbeh(true);
    return method == GCP::Method::HF3c ? hf : pbeh;
}

struct Radial
{
    double energy, force_over_r;
};

// In prolate coordinates r1,2 = h(u ± v), h=R/2, the Jacobian restores
// one radial power on each centre. Scale A_a by h^(a+1) inside its
// recurrence to avoid large inverse powers of R. Then
// S = N1 N2/2 sum c_b h^b A_scaled[n+m-b] B_b.
// Differentiating the unscaled integrals raises each moment by one.
// Work and storage are bounded by order seven per listed pair.
template <bool forces>
Radial evaluate_pair(const Fit& fit, const PairData& pair, double r2)
{
    const double r = std::sqrt(r2);
    const double h = .5 * r;
    const double q = pair.difference * r;
    const int degree = pair.n + pair.m;
    const int order = degree + (forces ? 1 : 0);
    const auto angular_moment = angular(q, order);
    Moments radial{};
    const double inverse = .5 / pair.mean;
    radial[0] = inverse * std::exp(-pair.mean * r);
    double boundary = radial[0];
    for (int k = 1; k <= order; ++k)
    {
        boundary *= h;
        radial[k] = boundary + k * inverse * radial[k - 1];
    }
    static constexpr auto coefficients = expansions();
    const auto& c = coefficients[pair.n][pair.m];
    double overlap = 0;
    double raised = 0;
    double power = 1;
    for (int b = 0; b <= degree; ++b)
    {
        const int a = degree - b;
        const double factor = c[b] * power;
        overlap += factor * radial[a] * angular_moment[b];
        if constexpr (forces)
        {
            raised +=
                factor * (2 * pair.mean * radial[a + 1] * angular_moment[b] + q * radial[a] * angular_moment[b + 1]);
        }
        power *= h;
    }
    const double root = std::sqrt(pair.normalization * overlap);
    if (root < noise)
        return {};
    const double exponent = fit.alpha * std::pow(r, fit.beta);
    const double attenuation = std::exp(-exponent) / root;
    // The noise screen applies to each acceptor before the missing energy.
    const double weight = (attenuation * pair.acceptor_j < noise ? 0 : pair.forward) +
                          (attenuation * pair.acceptor_i < noise ? 0 : pair.reverse);
    if (weight == 0)
        return {};
    double damping = 1;
    if (pair.inverse_radius > 0)
    {
        const double ratio2 = r2 * pair.inverse_radius * pair.inverse_radius;
        const double t = 4 * ratio2 * ratio2 * ratio2;
        damping = t / (1 + t);
    }
    const double energy = weight * attenuation * damping;
    if constexpr (!forces)
        return {energy, 0};
    const double log_slope = degree + 1 - raised / overlap; // R S'/S
    return {energy, energy * (fit.beta * exponent + .5 * log_slope - 6 * (1 - damping)) / r2};
}
} // namespace

GCP::GCP(Method method) : PairPotential(60), method_(method)
{
    if (method != Method::HF3c && method != Method::PBEh3c)
        throw std::invalid_argument("GCP: choose HF3c or PBEh3c");
}

units::Conversion GCP::cutoff_conversion(const units::UnitSystem& run) const
{
    constexpr auto au = units::PhysicalUnits::from_style(units::Style::electron);
    return {au.length(), run.physical().length()};
}

std::span<const GhostField> GCP::declare_ghosts() const
{
    static constexpr GhostField fields[]{GhostField::read_each_step(kAtom_x, "gcp"),
                                         GhostField::read_each_step(kAtom_y, "gcp"),
                                         GhostField::read_each_step(kAtom_z, "gcp")};
    return fields;
}

void GCP::build(const BuildContext& ctx)
{
    units_.prepare(ctx.runtime.units.physical());
    const auto& frame = ctx.frame;
    const int n = frame.nlocal();
    if (n)
        (void)frame.span(kAtom_atomic_number);
    species_.resize(n);
    positions_.resize(n);
    forces_.resize(n);
    (void)parameters(method_);
}

void GCP::invalidate_inputs(InputChange /*changes*/, const BuildContext& ctx) { build(ctx); }

void GCP::compute(const LaunchContext& ctx)
{
    const auto& frame = ctx.frame;
    const auto& md = ctx.runtime.md;
    const auto* list = md.pair_list;
    const double reach = cutoff_conversion(ctx.runtime.units)(pair_cutoff());
    if (!list || list->cutoff < reach || !(list->cutoff + md.neighbor_skin > reach))
    {
        throw std::invalid_argument(
            "GCP: register a half neighbor list covering 60 Bohr with positive skin or extra reach");
    }
    const int n = frame.nlocal();
    if (species_.size() != static_cast<std::size_t>(n))
        throw std::runtime_error("GCP: rebuild after changing the atom count");
    if (!n)
        return;

    const auto numbers = frame.span(kAtom_atomic_number);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const ImageInt* images = nullptr;
    if (frame.has("atoms", kAtom_image.key) && !frame.block("atoms").unset(kAtom_image.key))
        images = frame.span(kAtom_image);
    bool wrapped = false;
    const bool forces = ctx.forces_requested && ctx.runtime.exec.forces_requested;
    for (int i = 0; i < n; ++i)
    {
        species_[i] = internal::gcp_charge(numbers[i]);
        const auto shift = images ? cpu::internal::image_offset(frame.box, images, i) : Vec3::zeros();
        wrapped |= shift.norm_squared() > 0;
        positions_[i] = Vec3{x[i], y[i], z[i]} + shift;
        if (!std::isfinite(positions_[i].norm_squared()))
            throw std::invalid_argument("GCP: supply finite positions");
        if (forces)
            forces_[i] = Vec3::zeros();
    }
    if (wrapped && frame.nghost() && (!md.image_owner || md.image_owner_rows != frame.n_total()))
        throw std::runtime_error("GCP: all molecular images must have local owners");
    double shortest = std::numeric_limits<double>::infinity();
    for (int d = 0; d < 3; ++d)
    {
        if (frame.box.periodic()[d])
            shortest = std::min(shortest, frame.box.face_height(d));
    }

    double energy = 0;
    const auto& fit = parameters(method_);
    const double cutoff_squared = std::min(pair_cutoff() * pair_cutoff(), fit.screen_squared);
    list->for_each_pair([&](int i, int image) {
        if (image >= n && !wrapped)
            return;
        const int j = image < n ? image : md.image_owner[image];
        if (i == j)
            return;
        const auto delta = positions_[i] - positions_[j];
        if (wrapped)
        {
            // Only the image restoring the caller's molecular displacement
            // contributes. A different lattice shift differs by at least one face height.
            const Vec3 listed{x[i] - x[image], y[i] - y[image], z[i] - z[image]};
            if ((delta - listed).norm_squared() > .25 * shortest * shortest)
                return;
        }
        const auto dr = delta * units_.to_bohr;
        const double r2 = dr.norm_squared();
        if (r2 > cutoff_squared)
            return;
        if (!(r2 > 0))
            throw std::invalid_argument("GCP: supply distinct nuclear positions");
        const auto [lo, hi] = std::minmax(species_[i], species_[j]);
        const auto& pair = fit.pairs[hi * (hi - 1) / 2 + lo - 1];
        if (pair.forward == 0 && pair.reverse == 0)
            return;
        const auto term = forces ? evaluate_pair<true>(fit, pair, r2) : evaluate_pair<false>(fit, pair, r2);
        energy += term.energy;
        if (forces)
        {
            const auto force = dr * term.force_over_r;
            forces_[i] = forces_[i] + force;
            forces_[j] = forces_[j] - force;
        }
    });
    ctx.frame.meta.get(kEnergy) += energy * units_.from_hartree;
    if (!forces)
        return;
    const auto fx = ctx.frame.span(kAtom_fx);
    const auto fy = ctx.frame.span(kAtom_fy);
    const auto fz = ctx.frame.span(kAtom_fz);
    for (int i = 0; i < n; ++i)
    {
        fx[i] += units_.from_atomic_force * forces_[i][0];
        fy[i] += units_.from_atomic_force * forces_[i][1];
        fz[i] += units_.from_atomic_force * forces_[i][2];
    }
}
} // namespace ATV::cpu::scf
