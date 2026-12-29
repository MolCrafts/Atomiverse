#include "atomiverse/cpu/potentials/pair_colloid.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>

#include "atomiverse/core/pair_kernel.h"

namespace ATV::cpu
{
PairColloid::PairColloid(const std::map<std::pair<int, int>, Coefficient>& coeffs, double cutoff, bool shift,
                         std::array<double, 3> special)
    : PairPotential(0), weights_(special)
{
    if (coeffs.empty() || !(cutoff > 0 && std::isfinite(cutoff)))
        throw std::invalid_argument("Colloid needs coefficients and a positive finite cutoff");
    for (double w : special)
    {
        if (!(w >= 0 && w <= 1))
            throw std::invalid_argument("Colloid special weights must be in [0,1]");
    }
    for (const auto& [key, row] : coeffs)
    {
        const auto [i, j] = key;
        if (i < 0 || j < 0 || (i != j && coeffs.contains({j, i})))
            throw std::invalid_argument("Colloid needs unique unordered nonnegative type pairs");
        if (i == j && row.diameter_i != row.diameter_j)
            throw std::invalid_argument("Colloid needs equal diameters for like types");
        width_ = std::max(width_, static_cast<std::size_t>(std::max(i, j)) + 1);
    }
    if (width_ * (width_ + 1) / 2 != coeffs.size())
        throw std::invalid_argument("Colloid needs every type pair starting from type 0");
    table_.reserve(width_ * width_);
    for (std::size_t i = 0; i < width_; ++i)
    {
        for (std::size_t j = 0; j < width_; ++j)
        {
            if (i > j)
            {
                table_.push_back(table_[j * width_ + i]);
                continue;
            }
            const auto& row = coeffs.contains({i, j}) ? coeffs.at({i, j}) : coeffs.at({j, i});
            const double radius = row.cutoff.value_or(cutoff);
            table_.emplace_back(row, radius, shift);
            set_pair_cutoff_(std::max(pair_cutoff(), radius));
        }
    }
}

PairColloid::Entry::Entry(const Coefficient& coeff, double radius, bool shift)
    : cutoff_sq(radius * radius), contact_sq(0), hamaker(coeff.hamaker), sigma_sq(coeff.sigma * coeff.sigma)
{
    const double a = coeff.diameter_i / 2;
    const double b = coeff.diameter_j / 2;
    const double s = a + b;
    contact_sq = s * s;
    const double sigma3 = sigma_sq * coeff.sigma;
    sigma6 = sigma3 * sigma3;
    if (!(std::isfinite(hamaker) && coeff.sigma > 0 && std::isnormal(sigma6) && (coeff.diameter_i == 0 || a > 0) &&
          (coeff.diameter_j == 0 || b > 0) && radius > s && std::isnormal(cutoff_sq) && cutoff_sq > contact_sq))
    {
        throw std::invalid_argument(
            "Colloid needs finite A, positive sigma, nonnegative diameters and cutoff above contact");
    }
    if (a > 0 && b > 0)
    {
        h = a * a + b * b;
        m = 2 * a * b;
        difference_sq = (a - b) * (a - b);
        const double n = m * m;
        const double h2 = h * h;
        // Collect the even sum of the four surface terms over their common
        // denominator (see radial). Store P(x) in ascending powers of x.
        polynomial = {(35 * n + 504 * h2) * n * n * n,
                      (2268 * n + 1920 * h2) * h * n * n,
                      (1834 * n + 12312 * h2) * n * n,
                      (18444 * n + 8960 * h2) * h * n,
                      (7632 * n + 25704 * h2) * n,
                      (21588 * n + 4480 * h2) * h,
                      5334 * n + 7560 * h2,
                      3780 * h,
                      525};
        repulsion = 16.0 / 37800 * hamaker * sigma6 * m * m * m;
        if (!std::isnormal(m) || !std::isfinite(repulsion) || !std::isfinite(polynomial.front()))
            throw std::invalid_argument("Colloid cannot represent sphere coefficients");
    }
    else if (s > 0)
    {
        mixed_scale = hamaker * sigma3 * s * contact_sq;
        if (!std::isnormal(contact_sq) || !std::isfinite(mixed_scale))
            throw std::invalid_argument("Colloid cannot represent point-sphere coefficients");
    }
    if (shift)
    {
        offset = radial(cutoff_sq).energy;
        if (!std::isfinite(offset))
            throw std::invalid_argument("Colloid cannot represent the energy shift");
    }
}

// Everaers & Ejtehadi, Phys. Rev. E 67, 041710 (2003). Return (-2 dU/dq, U)
// for q = r² before shifting or special weights.
md::PairTerm PairColloid::Entry::radial(double q) const
{
    if (contact_sq == 0)
    {
        const auto lj = potentials::LJKernel{hamaker / 144, sigma_sq, cutoff_sq, 0}.raw(q, 0., 0.);
        return {lj.fpair, lj.energy};
    }
    if (m == 0)
    {
        const double inv = 1 / (q - contact_sq);
        const double inv3 = inv * inv * inv;
        const double scale = mixed_scale * inv3;
        const double z = sigma6 * inv3 * inv3;
        const double b = contact_sq;
        const double energy = (2. / 9) * scale * (z * (((q + 4.2 * b) * q + 3 * b * b) * q + b * b * b / 3) - 1);
        const double force = (4. / 15) * scale * inv * (2 * z * (q + b) * (5 * (q * q + b * b) + 22 * b * q) - 5);
        return {force, energy};
    }

    // x=q-a²-b², m=2ab, D=x²-m². Factor D at the two surface distances.
    // Attraction bracket = 2[y/(1-y²)-atanh(y)], y=m/x. The odd series
    // below avoids cancellation for small spheres (relative tail < 2e-16).
    const double x = q - h;
    const double gap = q - contact_sq;
    const double inv = 1 / (gap * (q - difference_sq));
    const double y = m / x;
    double bracket = 0;
    if (y < 0.1)
    {
        const double z = y * y;
        bracket =
            y * z *
            (4. / 3 +
             z * (8. / 5 +
                  z * (12. / 7 + z * (16. / 9 + z * (20. / 11 + z * (24. / 13 + z * (28. / 15 + z * 32. / 17)))))));
    }
    else
    {
        bracket = 2 * m * x * inv - std::log1p(2 * m / gap);
    }
    const double delta = 2 * m * inv;
    const double attraction_force = -hamaker / 3 * m * delta * delta;

    // Combine +/- (a+b), +/- (a-b) before evaluation: the signed sum of
    // [t²+5zt+30k]/(r t^7), t=r+z, k=+/-ab, is 16 m³ P(x)/D^7.
    // Simultaneous Horner evaluation of P and P' avoids cancellation of
    // the four large terms and needs no square root or integer powers.
    double p = polynomial.back();
    double dp = 0;
    for (int i = 7; i >= 0; --i)
    {
        dp = dp * x + p;
        p = p * x + polynomial[i];
    }
    const double inv3 = inv * inv * inv;
    const double scale = repulsion * inv3 * inv3 * inv;
    return {attraction_force + 2 * scale * (14 * x * inv * p - dp), scale * p - hamaker / 6 * bracket};
}

std::span<const GhostField> PairColloid::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_type, "PairColloid")};
    return fields;
}

void PairColloid::build(const BuildContext& ctx)
{
    loop_.build(ctx);
    special_.build(ctx.frame, weights_[0], weights_[1], weights_[2]);
}

void PairColloid::compute(const LaunchContext& ctx)
{
    const auto& frame = ctx.frame;
    if (!frame.has("atoms", kAtom_type.key))
        throw std::invalid_argument("Colloid requires atoms.type_id");
    const auto types = frame.span(kAtom_type);
    for (int i = 0; i < frame.n_total(); ++i)
    {
        if (static_cast<std::size_t>(types[i]) >= width_)
            throw std::invalid_argument("Colloid needs coefficients for every atoms.type_id");
    }
    const double outer = pair_cutoff() * pair_cutoff();
    const auto view = special_.rows(frame, md::PairLoop::covering_list(ctx, outer, "Colloid"));
    std::atomic<bool> overlap{false};
    struct Kernel
    {
        const Entry* table;
        std::size_t width;
        const int* type;
        double outer;
        const double* scales;
        std::atomic<bool>& overlap;
        [[nodiscard]] double cutoff_sq() const { return outer; }
        [[nodiscard]] const Entry* row(int i) const { return table + width * type[i]; }
        [[nodiscard]] bool singular_at_zero(int /*i*/, int /*j*/) const { return true; }
        md::PairTerm term(const Entry* row_i, int j, double weight, double q) const
        {
            const auto& e = row_i[type[j]];
            if (q >= e.cutoff_sq)
                return {};
            if (q <= e.contact_sq)
            {
                overlap.store(true, std::memory_order_relaxed);
                return {};
            }
            const auto value = e.radial(q);
            return {weight * value.fpair, weight * (value.energy - e.offset)};
        }
        md::PairTerm operator()(const Entry* row_i, const md::PairSite& p, const md::PairChunk& /*unused*/) const
        {
            return term(row_i, p.j, scales ? scales[p.entry] : 1, p.r2);
        }
    };
    const Kernel kernel{table_.data(), width_, types.data(), outer, view.scales, overlap};
    const auto totals =
        view.direct ? loop_.run(ctx, view.rows, internal::SpecialPairRows::Direct{kernel, special_.topology(frame)})
                    : loop_.run(ctx, view.rows, kernel);
    if (overlap.load(std::memory_order_relaxed))
        throw std::runtime_error("Colloid requires center separation above contact");
    totals.flush_to(ctx);
}
} // namespace ATV::cpu
