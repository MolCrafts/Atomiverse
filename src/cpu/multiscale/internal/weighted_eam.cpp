/// @file cpu/multiscale/internal/weighted_eam.cpp
#include "atomiverse/cpu/multiscale/internal/weighted_eam.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

#include "atomiverse/cpu/device/team.h"
#include "compensated_sum.h"
#include "eam_switch.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{

#ifdef _OPENMP
// Bound scratch by one block, even for a complete 4096-site graph.
constexpr int block_size = 2048;
#endif

bool finite(const Vec3& v) { return std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z()); }

double pair_shift(const EAMPotential& potential, double cutoff, double width)
{
    if (!(cutoff > 0 && std::isfinite(cutoff * cutoff) && width >= 0 && width <= cutoff))
        throw std::invalid_argument("WeightedEAM: expected a positive cutoff and width in [0, cutoff]");
    if (width > 0 && width < cutoff * minimum_switch_fraction)
        throw std::invalid_argument("WeightedEAM: a nonzero switching width must be at least cutoff / 4096");
    const double shift = potential.phi(cutoff);
    if (!std::isfinite(shift))
        throw std::invalid_argument("WeightedEAM: pair shift overflow");
    return shift;
}

// Curvature amplifies a radius error by up to O(width^-3). Near either
// endpoint b, evaluate b-r as (b²-r²)/(b+r) before normalizing. Keep
// the tails of the coordinate differences even when r rounds to b.
struct SwitchCoordinate
{
    long double t;
    long double complement;
};

SwitchCoordinate switch_coordinate(const Vec3& a, const Vec3& b, long double r, long double cutoff, long double width)
{
    if (r < cutoff - 2 * width)
        return {1, 0};
    if (r > cutoff + width)
        return {0, 1};
    CompensatedSum gap;
    gap.add_product(cutoff, cutoff);
    for (int d = 0; d < 3; ++d)
    {
        CompensatedSum delta;
        delta.add(b[d]);
        delta.add(-a[d]);
        gap.add(delta, a[d]);
        gap.add(delta, -b[d]);
    }
    if (r >= cutoff - width / 2)
    {
        const auto t = std::max(0.L, gap.extended_value() / (cutoff + r) / width);
        return {t, 1 - t};
    }

    gap.add_product(-2 * cutoff, width);
    gap.add_product(width, width);
    // Near the inner endpoint, forming 1 - t again loses the small distance
    // that sets the switch curvature, especially with binary64 long double.
    const auto complement = std::max(0.L, -gap.extended_value() / (cutoff - width + r) / width);
    return {1 - complement, complement};
}

void add_bond_block(std::span<long double> matrix, std::span<const long double> jump,
                    const std::array<long double, 9>& block)
{
    const auto m = jump.size();
    const auto size = 3 * m;
    for (std::size_t a = 0; a < m; ++a)
    {
        if (jump[a] == 0)
            continue;
        for (std::size_t b = 0; b < m; ++b)
        {
            if (jump[b] == 0)
                continue;
            const auto factor = jump[a] * jump[b];
            for (int d = 0; d < 3; ++d)
            {
                for (int e = 0; e < 3; ++e)
                    matrix[(3 * a + d) * size + 3 * b + e] += factor * block[3 * d + e];
            }
        }
    }
}

void add_embedding_curvature(std::span<long double> matrix, std::span<const long double> gradient,
                             std::span<const long double> densities, std::span<const long double> slopes)
{
    const auto size = gradient.size() / densities.size();
    // F″(ρ) = −F′(ρ)/(2ρ). Form each outer product only after adding
    // all incident bonds, so neighbors of the same site also interact.
    for (std::size_t i = 0; i < densities.size(); ++i)
    {
        const auto rho = densities[i];
        const auto curvature = -0.5L * slopes[i] / rho;
        const auto row = gradient.subspan(i * size, size);
        for (std::size_t a = 0; a < size; ++a)
        {
            if (row[a] != 0.0)
            {
                for (std::size_t b = 0; b < size; ++b)
                    matrix[a * size + b] += curvature * (row[a] * row[b]);
            }
        }
    }
}

// A worker writes only its own bond. Join before the ordered scatter, so
// neither endpoint nor the virial depends on the number of workers.
template <class Term, class Compute, class Scatter>
void process_bonds(std::span<const SiteBond> bonds, [[maybe_unused]] std::vector<Term>& block,
                   [[maybe_unused]] int team, const Compute& compute, const Scatter& scatter)
{
#ifdef _OPENMP
    if (team > 1)
    {
        while (!bonds.empty())
        {
            const auto size = std::min(block.size(), bonds.size());
#pragma omp parallel for schedule(static) num_threads(team)
            for (std::size_t k = 0; k < size; ++k)
                block[k] = compute(bonds[k]);
            for (std::size_t k = 0; k < size; ++k)
                scatter(bonds[k], block[k]);
            bonds = bonds.subspan(size);
        }
        return;
    }
#endif
    for (const auto& bond : bonds)
        scatter(bond, compute(bond));
}

} // namespace

WeightedEAM::WeightedEAM(EAMPotential potential, int count, double cutoff, double width)
    : potential_(potential), cutoff_(cutoff), width_(width)
{
    if (count < 2 || count > 4096)
        throw std::invalid_argument("WeightedEAM: expected 2 to 4096 sites");
    shift_ = pair_shift(potential, cutoff, width);
    scratch_.resize(count);
    derivative_.resize(count);
#ifdef _OPENMP
    if (count * (count - 1) / 2 >= block_size)
    {
        density_block_.resize(block_size);
        force_block_.resize(block_size);
    }
#endif
}

EAMPartition WeightedEAM::evaluate(std::span<const SiteBond> bonds, std::span<const double> weights,
                                   std::span<EAMSite> sites)
{
    if (weights.size() != scratch_.size() || sites.size() != scratch_.size())
        throw std::invalid_argument("WeightedEAM: expected one weight and one output per site");
    for (double weight : weights)
    {
        if (!(weight >= 0 && weight <= 1))
            throw std::invalid_argument("WeightedEAM: expected weights in [0, 1]");
    }

    const double rc2 = cutoff_ * cutoff_;
    std::ranges::fill(scratch_, EAMSite{0, 0, Vec3::zeros(), Vec3::zeros()});
    int team = 1;
#ifdef _OPENMP
    if (!density_block_.empty() && !omp_in_parallel())
        team = device::team_for(static_cast<std::int64_t>(bonds.size()), block_size / 2);
#endif
    // Keep the factors for pair energy and currents separate until the
    // ordered additions, preserving the original multiply-add rounding.
    const auto density_term = [&](const SiteBond& bond) -> DensityTerm {
        const double r2 = bond.delta.norm_squared();
        if (!(r2 > 0 && r2 < rc2))
            return {r2, 0, 0, 0};
        const double r = std::sqrt(r2);
        const double w = switching(cutoff_ - r, width_).value;
        const double density = w * potential_.f(r);
        return {r2, density, .5 * w, potential_.phi(r) - shift_};
    };
    // Density workers never dereference unchecked indices. Validate in
    // input order across blocks, including every skin bond.
    std::pair previous{-1, -1};
    const auto add_density = [&](const SiteBond& bond, const DensityTerm& term) {
        const auto& [i, j, delta] = bond;
        if (i < 0 || i >= j || j >= static_cast<int>(sites.size()) || std::pair{i, j} <= previous)
            throw std::invalid_argument("WeightedEAM: expected strictly sorted site pairs with i < j");
        previous = {i, j};
        if (!(term.r2 > 0 && std::isfinite(term.r2)))
            throw std::invalid_argument("WeightedEAM: invalid bond length");
        if (term.r2 >= rc2)
            return;
        const double pair = term.half_weight * term.shifted_pair;
        scratch_[i].density += term.density;
        scratch_[j].density += term.density;
        scratch_[i].energy += pair;
        scratch_[j].energy += pair;
    };
    process_bonds(bonds, density_block_, team, density_term, add_density);

    EAMPartition result{};
    for (std::size_t i = 0; i < scratch_.size(); ++i)
    {
        auto& site = scratch_[i];
        site.energy += potential_.F(site.density);
        if (!std::isfinite(site.density) || !std::isfinite(site.energy))
            throw std::invalid_argument("WeightedEAM: site density or energy overflow");
        result.energy += weights[i] * site.energy;
        derivative_[i] = potential_.dF(site.density);
    }

    const auto force_term = [&](const SiteBond& bond) -> ForceTerm {
        const auto& [i, j, delta] = bond;
        const double r2 = delta.norm_squared();
        if (r2 >= rc2)
            return {};
        const double r = std::sqrt(r2);
        const auto [w, dw] = switching(cutoff_ - r, width_);
        const double dp = .5 * (w * potential_.dphi(r) + dw * (potential_.phi(r) - shift_));
        const double dg = w * potential_.df(r) + dw * potential_.f(r);
        const double bi = dp + derivative_[i] * dg;
        const double bj = dp + derivative_[j] * dg;
        // Each velocity couples to the opposite derivative after the local
        // site derivative cancels its kinetic contribution.
        const double difference = weights[i] - weights[j];
        return {delta.x() / r,   delta.y() / r,   delta.z() / r, weights[i] * bi + weights[j] * bj,
                difference * bj, difference * bi, true};
    };
    const auto add_force = [&](const SiteBond& bond, const ForceTerm& term) {
        if (!term.active)
            return;
        const auto& [i, j, delta] = bond;
        auto& a = scratch_[i];
        auto& b = scratch_[j];
        const double fx = term.nx * term.force;
        const double fy = term.ny * term.force;
        const double fz = term.nz * term.force;
        a.force.x() += fx;
        a.force.y() += fy;
        a.force.z() += fz;
        b.force.x() -= fx;
        b.force.y() -= fy;
        b.force.z() -= fz;
        a.current.x() += term.nx * term.current_i;
        a.current.y() += term.ny * term.current_i;
        a.current.z() += term.nz * term.current_i;
        b.current.x() += term.nx * term.current_j;
        b.current.y() += term.ny * term.current_j;
        b.current.z() += term.nz * term.current_j;
        auto& v = result.virial;
        v[0] -= delta.x() * fx;
        v[1] -= delta.y() * fy;
        v[2] -= delta.z() * fz;
        v[3] -= delta.x() * fy;
        v[4] -= delta.x() * fz;
        v[5] -= delta.y() * fz;
    };
    process_bonds(bonds, force_block_, team, force_term, add_force);
    for (const auto& site : scratch_)
    {
        if (!finite(site.force) || !finite(site.current))
            throw std::invalid_argument("WeightedEAM: force or current overflow");
    }
    if (!std::isfinite(result.energy) ||
        !std::ranges::all_of(result.virial, [](double value) { return std::isfinite(value); }))
        throw std::invalid_argument("WeightedEAM: energy or virial overflow");

    std::ranges::copy(scratch_, sites.begin());
    return result;
}

std::vector<double> projected_stiffness(EAMPotential potential, std::span<const Vec3> reference,
                                        std::span<const double> weights, std::size_t free_nodes, double cutoff,
                                        double width)
{
    const auto n = reference.size();
    const auto m = free_nodes;
    if (n < 2 || n > 4096 || !m || m > 256 || weights.size() != n * m || !(width > 0) ||
        !std::ranges::all_of(weights, [](double w) { return std::isfinite(w); }))
        throw std::invalid_argument("Invalid projected stiffness map or switching width");

    // Use the same switch coordinate for density and both derivatives.
    // Retain extended precision through the radial powers and embedding
    // derivatives: in a thin switch their errors scale as 1/width².
    const auto shift = pair_shift(potential, cutoff, width);
    struct Bond
    {
        std::size_t i, j;
        long double r, t, complement;
    };
    std::vector<Bond> bonds;
    std::vector<long double> densities(n);
    std::vector<long double> slopes(n);
    const auto power = [&](long double r, int exponent) {
        const auto ratio = potential.a() / r;
        long double result = 1;
        for (int k = 0; k < exponent; ++k)
            result *= ratio;
        return result;
    };
    const auto value = [](long double t) { return t * t * t * (10 - t * (15 - 6 * t)); };
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = i + 1; j < n; ++j)
        {
            long double r2 = 0;
            for (int d = 0; d < 3; ++d)
            {
                const auto dx = static_cast<long double>(reference[j][d]) - reference[i][d];
                r2 += dx * dx;
            }
            if (!(r2 <= std::numeric_limits<double>::max() && static_cast<double>(r2) > 0))
                throw std::invalid_argument("Invalid reference bond length");
            const auto r = std::sqrt(r2);
            const auto [t, complement] = switch_coordinate(reference[i], reference[j], r, cutoff, width);
            if (t == 0)
                continue;
            const auto rho = value(t) * power(r, potential.m());
            densities[i] += rho;
            densities[j] += rho;
            bonds.push_back({i, j, r, t, complement});
        }
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        const auto rho = densities[i];
        if (!(rho > 0 && rho <= std::numeric_limits<double>::max() && static_cast<double>(rho) > 0))
            throw std::invalid_argument("Projected stiffness requires positive finite density at each site");
        slopes[i] = -0.5L * potential.eps() * potential.c() / std::sqrt(rho);
    }

    const auto size = 3 * m;
    std::vector<long double> matrix(size * size);
    std::vector<long double> gradient(n * size);
    std::vector<long double> jump(m);
    for (const auto& [i, j, r, t, complement] : bonds)
    {
        const auto w = value(t);
        const auto u = t * complement;
        const auto dw = -30 * u * u / width;
        const auto ddw = 60 * u * (1 - 2 * t) / width / width;

        // Differentiate the shifted pair potential and the unshifted density
        // through the switch. For either power law q, q″ = −(exponent+1)q′/r.
        const auto phi = potential.eps() * power(r, potential.n());
        const auto pair = phi - shift;
        const auto density = power(r, potential.m());
        const auto dp = -potential.n() * phi / r;
        const auto df = -potential.m() * density / r;
        const auto dg = w * df + dw * density;
        const auto slope = slopes[i] + slopes[j];
        const auto alpha = (w * dp + dw * pair + slope * dg) / r;
        const auto beta = ddw * (pair + slope * density) + 2 * dw * (dp + slope * df) -
                          w * ((potential.n() + 1) * dp + slope * (potential.m() + 1) * df) / r;

        if (!(phi <= std::numeric_limits<double>::max() && std::isfinite(alpha) && std::isfinite(beta)))
            throw std::invalid_argument("Projected stiffness bond overflow");

        // A bond contributes BᵀB times αI + (β−α)eeᵀ, B = Hⱼ−Hᵢ.
        std::array<long double, 3> direction;
        std::array<long double, 9> block;
        for (int d = 0; d < 3; ++d)
            direction[d] = (static_cast<long double>(reference[j][d]) - reference[i][d]) / r;
        for (int d = 0; d < 3; ++d)
        {
            for (int e = 0; e < 3; ++e)
                block[3 * d + e] = (d == e ? alpha : 0) + (beta - alpha) * (direction[d] * direction[e]);
        }

        for (std::size_t a = 0; a < m; ++a)
            jump[a] = static_cast<long double>(weights[j * m + a]) - weights[i * m + a];
        for (std::size_t a = 0; a < m; ++a)
        {
            if (jump[a] == 0.0)
                continue;
            for (int d = 0; d < 3; ++d)
            {
                const auto term = dg * jump[a] * direction[d];
                gradient[i * size + 3 * a + d] += term;
                gradient[j * size + 3 * a + d] += term;
            }
        }
        add_bond_block(matrix, jump, block);
    }

    add_embedding_curvature(matrix, gradient, densities, slopes);

    std::vector<double> result(matrix.size());
    for (std::size_t k = 0; k < matrix.size(); ++k)
    {
        if (!(std::abs(matrix[k]) <= std::numeric_limits<double>::max()))
            throw std::invalid_argument("Projected stiffness overflow");
        result[k] = static_cast<double>(matrix[k]);
    }
    return result;
}

namespace
{
// Compare step² sum |K_ij| to 4 M in units of the mass exponent. Each
// window keeps 512 exponents plus the two 53-bit product tails in range.
// All omitted terms are positive. Only a deficit small enough for their
// sum to close needs another window, with the full residual carried over.
bool below_step_bound(std::span<const double> row, double step, double mass)
{
    int step_exponent = 0;
    int mass_exponent = 0;
    const double fraction = std::frexp(step, &step_exponent);
    CompensatedSum residual;
    residual.add(-std::frexp(mass, &mass_exponent));
    const int offset = 2 * step_exponent - mass_exponent - 2;
    for (int shift = offset;; shift += 512)
    {
        bool more = false;
        CompensatedSum sum;
        for (const auto x : row)
        {
            if (x == 0)
                continue;
            const int exponent = std::ilogb(std::abs(x)) + shift;
            if (exponent >= 2)
            {
                if (shift == offset)
                    return false; // fraction >= 1/2, so this term alone reaches the bound.
                continue;         // Already included in an earlier window.
            }
            if (exponent < -510)
            {
                more = true;
            }
            else
            {
                sum.add(std::scalbn(std::abs(x), shift));
            }
        }
        CompensatedSum first;
        first.add(sum, fraction);
        CompensatedSum excess;
        excess.add(first, fraction);
        excess.add(residual, 1);
        const auto value = excess.extended_value();
        // At most 768 remaining terms, each strictly below 2^-510.
        if (value >= 0 || !more || value < -0x1p-500L)
            return value < 0;
        residual = {};
        residual.add(excess, 0x1p512L);
    }
}

// Test the diagonally scaled matrix minus a roundoff margin, not just
// the individual pivots. Do not modify the operator used for forces.
void require_positive(std::size_t n, const auto& entry, std::span<const long double> shifted_diagonal = {})
{
    std::vector<long double> scale(n);
    std::vector<long double> lower(n * n);
    for (std::size_t i = 0; i < n; ++i)
    {
        const long double diagonal = entry(i, i);
        if (!(diagonal > 0 && std::isfinite(diagonal)))
            throw std::invalid_argument("Nonpositive projected diagonal");
        scale[i] = std::sqrt(diagonal);
    }

    const auto margin = 64 * n * std::numeric_limits<double>::epsilon();
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            long double x = i == j ? 1.L - margin : entry(i, j) / scale[i] / scale[j];
            if (i == j && !shifted_diagonal.empty())
            {
                // S - margin D already includes the physical margin. Reserve
                // roundoff on each shifted diagonal before a small pivot can
                // amplify cancellation in later rows.
                const auto resolution = 2 * n * std::numeric_limits<long double>::epsilon();
                const long double diagonal = entry(i, i);
                x = (shifted_diagonal[i] / diagonal) * (1 - resolution);
            }
            for (std::size_t k = 0; k < j; ++k)
                x -= lower[i * n + k] * lower[j * n + k];
            if (!std::isfinite(x) || (i == j && !(x > 0)))
                throw std::invalid_argument("Nonpositive or unresolved projected direction");
            lower[i * n + j] = i == j ? std::sqrt(x) : x / lower[j * n + j];
        }
    }
}

// On binary64 long double, a single rounded factor can erase even the
// adjacent representable value above the shift. Carry the first correction
// to each Cholesky root and quotient, retaining the same 64-bit-significand
// safety reserve as the extended-precision factorization.
struct CholeskyEntry
{
    long double value;
    long double correction;
};

void subtract_product(CompensatedSum& x, long double a, long double b)
{
    // After diagonal scaling even a subnormal off-diagonal product can
    // safely be accumulated at its representable precision.
    const auto product = a * b;
    x.add(-product);
    x.add(std::fma(-a, b, product));
}

[[maybe_unused]] void require_shifted_positive(std::span<const double> slow, std::span<const long double> shifted,
                                               std::span<const long double> correction, std::span<const int> scale)
{
    const auto n = shifted.size();
    std::vector<CholeskyEntry> lower(n * n);
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            CompensatedSum x;
            if (i == j)
            {
                x.add(shifted[i]);
                x.add(correction[i]);
                subtract_product(x, 2 * n * 0x1p-63L, x.extended_value());
            }
            else
            {
                x.add(std::scalbn(slow[i * n + j], scale[i / 3] + scale[j / 3]));
            }
            for (std::size_t k = 0; k < j; ++k)
            {
                const auto& a = lower[i * n + k];
                const auto& b = lower[j * n + k];
                subtract_product(x, a.value, b.value);
                x.add(-a.correction * b.value);
                x.add(-a.value * b.correction);
            }
            const auto pivot = x.extended_value();
            if (i == j && !(pivot > 0))
                throw std::invalid_argument("Nonpositive or unresolved projected direction");
            if (i == j)
            {
                const auto root = std::sqrt(pivot);
                subtract_product(x, root, root);
                lower[i * n + j] = {root, x.extended_value() / (2 * root)};
            }
            else
            {
                const auto& divisor = lower[j * n + j];
                const auto quotient = pivot / divisor.value;
                subtract_product(x, quotient, divisor.value);
                x.add(-quotient * divisor.correction);
                lower[i * n + j] = {quotient, x.extended_value() / divisor.value};
            }
        }
    }
}

} // namespace

void check_projected_step(std::span<const double> weights, std::span<const double> stiffness,
                          std::span<const double> free_mass, double step)
{
    const auto m = free_mass.size();
    const auto positive = [](double x) { return x > 0 && std::isfinite(x); };
    if (!m || m > 256 || weights.size() % m || !positive(step) || !std::ranges::all_of(free_mass, positive))
        throw std::invalid_argument("Invalid projected masses, step or map");
    const auto sites = weights.size() / m;
    const auto size = 3 * m;
    if (sites < 2 || sites < m || sites > 4096 || stiffness.size() != size * size)
        throw std::invalid_argument("Invalid projected dimensions");

    for (std::size_t i = 0; i < size; ++i)
    {
        for (std::size_t j = 0; j < size; ++j)
        {
            const double x = stiffness[i * size + j];
            if (!std::isfinite(x) || x != stiffness[j * size + i])
                throw std::invalid_argument("Expected a finite symmetric projected stiffness");
        }
        if (!below_step_bound(stiffness.subspan(i * size, size), step, free_mass[i / 3]))
            throw std::invalid_argument("Projected elastic step exceeds its strict stability bound");
    }

    // Test H independently: roundoff in K can lift a null mode. Rescale
    // each column before taking its norm so widely differing units are safe.
    std::vector<long double> columns(weights.size());
    for (std::size_t j = 0; j < m; ++j)
    {
        long double scale = 0;
        for (std::size_t i = 0; i < sites; ++i)
        {
            const long double x = weights[i * m + j];
            if (!std::isfinite(x))
                throw std::invalid_argument("Nonfinite projected displacement map");
            scale = std::max(scale, std::abs(x));
        }
        if (scale == 0)
            throw std::invalid_argument("Zero projected displacement column");
        for (std::size_t i = 0; i < sites; ++i)
            columns[j * sites + i] = weights[i * m + j] / scale;
    }
    require_positive(m, [&](std::size_t i, std::size_t j) {
        long double sum = 0;
        for (std::size_t k = 0; k < sites; ++k)
            sum += columns[i * sites + k] * columns[j * sites + k];
        return sum;
    });
    require_positive(size, [&](std::size_t i, std::size_t j) { return stiffness[i * size + j]; });
}

void check_projected_split(std::span<const double> weights, std::span<const double> stiffness,
                           std::span<const double> slow, std::span<const double> free_mass, double step)
{
    check_projected_step(weights, stiffness, free_mass, step);
    check_projected_step(weights, slow, free_mass, step);

    // The geometric preload is isotropic on each nodal block. Use the full
    // traces so a vanishing transverse direction cannot set its own scale.
    const auto size = 3 * free_mass.size();
    const auto margin = 64 * size * std::numeric_limits<double>::epsilon();
    constexpr bool narrow = std::numeric_limits<long double>::digits == std::numeric_limits<double>::digits;
    std::vector<long double> shifted(size);
    std::vector<long double> correction(narrow ? size : 0);
    std::vector<int> scale(free_mass.size());
    for (std::size_t a = 0; a < free_mass.size(); ++a)
    {
        if constexpr (narrow)
        {
            // A common power of two for all three axes preserves the nodal
            // trace. Apply the same congruence scaling to the off-diagonals.
            double largest = 0;
            for (std::size_t i = 3 * a; i < 3 * a + 3; ++i)
            {
                const auto index = i * (size + 1);
                largest = std::max({largest, stiffness[index], slow[index]});
            }
            scale[a] = -std::ilogb(largest) / 2;
        }
        const auto diagonal = [&](std::span<const double> matrix, std::size_t i) {
            return std::scalbn(static_cast<long double>(matrix[i * (size + 1)]), 2 * scale[a]);
        };
        CompensatedSum geometric;
        for (std::size_t i = 3 * a; i < 3 * a + 3; ++i)
        {
            geometric.add(diagonal(stiffness, i));
            geometric.add(-diagonal(slow, i));
        }
        // tr K + |tr(K-S)| is tr S or 2 tr K - tr S. Subtract the
        // individual products before rounding the shifted diagonal.
        const bool preload = geometric.extended_value() > 0;
        for (std::size_t i = 3 * a; i < 3 * a + 3; ++i)
        {
            CompensatedSum value;
            value.add(diagonal(slow, i));
            for (std::size_t j = 3 * a; j < 3 * a + 3; ++j)
            {
                if (preload)
                    subtract_product(value, 2 * margin, diagonal(stiffness, j));
                subtract_product(value, preload ? -margin : margin, diagonal(slow, j));
            }
            shifted[i] = value.extended_value();
            if constexpr (narrow)
            {
                value.add(-shifted[i]);
                correction[i] = value.extended_value();
            }
        }
    }
    if constexpr (narrow)
    {
        require_shifted_positive(slow, shifted, correction, scale);
    }
    else
    {
        require_positive(size, [&](std::size_t i, std::size_t j) { return slow[i * size + j]; }, shifted);
    }
}

} // namespace ATV::cpu::multiscale::internal
