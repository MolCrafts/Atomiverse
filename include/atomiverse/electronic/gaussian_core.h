/// Backend-neutral GPW Gaussian-core short-range correction. Atomic units.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ATV::gaussian_core
{
struct Site
{
    double position[3]; // Bohr; arbitrary unwrapped coordinates allowed.
    double charge;      // GTH valence charge, not atomic number.
    double sigma;       // Gaussian standard deviation = GTH rloc, Bohr.
};
struct Pair
{
    int atom_a, atom_b;
    double displacement[3]; // R_a - R_b - lattice image, Bohr.
    double charge_product;
    double gamma; // 1 / sqrt(2*(sigma_a^2+sigma_b^2)), inverse Bohr.
};
struct PairValue
{
    double energy;       // Hartree.
    double force_over_r; // Ha/Bohr^2; F_a = this * displacement is Ha/Bohr.
};
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline PairValue evaluate_pair(const Pair& pair)
{
    const double r2 = pair.displacement[0] * pair.displacement[0] + pair.displacement[1] * pair.displacement[1] +
                      pair.displacement[2] * pair.displacement[2];
    const double r = ::sqrt(r2);
    const double x = pair.gamma * r;
    const double energy = pair.charge_product * ::erfc(x) / r;
    constexpr double two_over_root_pi = 1.12837916709551257390;
    return {energy, (energy + two_over_root_pi * pair.charge_product * pair.gamma * ::exp(-x * x)) / r2};
}
struct TailBounds
{
    double energy = 0; // Absolute Hartree bound for all omitted pairs/images.
    double force = 0;  // Bound on each atom's omitted force norm, Ha/Bohr.
    double virial = 0; // Bound on omitted tensor Frobenius norm, Hartree.
};
class Model
{
    std::vector<Pair> pairs_;
    TailBounds tail_;
    friend Model make_model(const std::vector<Site>& /*sites*/, const std::array<double, 3>& /*cell*/,
                            bool /*periodic*/);

  public:
    [[nodiscard]] const std::vector<Pair>& pairs() const { return pairs_; }
    [[nodiscard]] TailBounds tail_bounds() const { return tail_; }
};

namespace detail
{
// For nearest-image base displacement |d_k| <= L_k/2, the image shell n has
// |d_k-L_k*n| >= L_k*(|n|-1/2). Bound each one-dimensional Gaussian sum by
// the first omitted term plus its monotone integral. The union of the three
// outside-cube sets is bounded by sum_k tail_k * product_{j!=k} total_j.
inline TailBounds image_tail(double gamma, double q, const std::array<double, 3>& cell,
                             const std::array<int, 3>& images)
{
    constexpr double root_pi = 1.77245385090551602730;
    double total[3];
    double tail[3];
    double nearest = std::numeric_limits<double>::infinity();
    for (int k = 0; k < 3; ++k)
    {
        const double y = gamma * cell[k];
        const double t = y * (images[k] + .5);
        total[k] = 1 + 2 * std::exp(-.25 * y * y) + root_pi / y * std::erfc(.5 * y);
        tail[k] = 2 * std::exp(-t * t) + root_pi / y * std::erfc(t);
        nearest = std::min(nearest, cell[k] * (images[k] + .5));
    }
    double gaussian_tail = 0;
    for (int k = 0; k < 3; ++k)
        gaussian_tail += tail[k] * total[(k + 1) % 3] * total[(k + 2) % 3];
    const double invr = 1 / nearest;
    const double prefactor = q / root_pi * gaussian_tail;
    const double invgr = invr / gamma;
    return {prefactor * invgr * invr, prefactor * (invgr * invr * invr + 2 * gamma * invr),
            prefactor * (invgr * invr + 2 * gamma)};
}
inline bool positive_half(int x, int y, int z) { return x > 0 || (x == 0 && (y > 0 || (y == 0 && z > 0))); }
inline void validate(const std::vector<Site>& sites, const std::array<double, 3>& cell, bool periodic)
{
    if (sites.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("Gaussian-core site count overflow");
    if (periodic)
    {
        for (double length : cell)
        {
            if (!(length > 0) || !std::isfinite(length))
                throw std::invalid_argument("Gaussian-core invalid periodic cell");
        }
    }
    for (const auto& site : sites)
    {
        if (!(site.sigma > 0) || !std::isfinite(site.sigma) || !(site.charge >= 0) || !std::isfinite(site.charge))
            throw std::invalid_argument("Gaussian-core invalid charge/width");
        for (double x : site.position)
        {
            if (!std::isfinite(x))
                throw std::invalid_argument("Gaussian-core nonfinite position");
        }
    }
}

/// Pair of sites at their nearest images, or as given when not periodic.
inline Pair nearest_pair(const std::vector<Site>& sites, int a, int b, const std::array<double, 3>& cell, bool periodic)
{
    const auto& left = sites[a];
    const auto& right = sites[b];
    Pair pair{a, b, {}, left.charge * right.charge, 1 / (std::numbers::sqrt2 * std::hypot(left.sigma, right.sigma))};
    if (!(pair.gamma > 0) || !std::isfinite(pair.gamma) || !std::isfinite(pair.charge_product))
        throw std::overflow_error("Gaussian-core parameter overflow");
    for (int k = 0; k < 3; ++k)
    {
        // Wrap each position before subtracting: do not let large, independent
        // lattice translations invalidate the tail bound.
        pair.displacement[k] =
            periodic
                ? std::remainder(std::remainder(left.position[k], cell[k]) - std::remainder(right.position[k], cell[k]),
                                 cell[k])
                : left.position[k] - right.position[k];
        if (!std::isfinite(pair.displacement[k]))
            throw std::overflow_error("Gaussian-core separation overflow");
    }
    if (a != b && pair.displacement[0] == 0 && pair.displacement[1] == 0 && pair.displacement[2] == 0)
        throw std::invalid_argument("Gaussian-core coincident charged sites");
    return pair;
}

struct ImageRange
{
    std::array<int, 3> count{}; // Images per direction and side.
    TailBounds omitted;
};

/// Smallest image range whose omitted energy, force and virial stay below @p budget.
inline ImageRange converge_images(const Pair& pair, const std::array<double, 3>& cell, double budget)
{
    constexpr int max_images = std::numeric_limits<int>::max() / 4;
    for (int x = 6; x <= 64; ++x)
    {
        ImageRange range;
        for (int k = 0; k < 3; ++k)
        {
            const double count = std::max(0.0, std::ceil(x / (pair.gamma * cell[k]) - .5));
            if (!std::isfinite(count) || count > max_images)
                throw std::overflow_error("Gaussian-core image count overflow");
            range.count[k] = static_cast<int>(count);
        }
        range.omitted = image_tail(pair.gamma, pair.charge_product, cell, range.count);
        const auto& [energy, force, virial] = range.omitted;
        if (!std::isfinite(energy) || !std::isfinite(force) || !std::isfinite(virial))
            throw std::overflow_error("Gaussian-core nonfinite tail bound");
        if (energy <= budget && force <= budget && virial <= budget)
            return range;
    }
    throw std::overflow_error("Gaussian-core tail bound cannot be represented");
}

/// Conservative representability bounds avoid doing the pair's scientific
/// radial evaluation on the cold geometry path; each backend executes
/// evaluate_pair.
inline void require_representable(const Pair& pair)
{
    double r2 = 0;
    for (double d : pair.displacement)
        r2 += d * d;
    if (!(r2 > 0) || !std::isfinite(r2))
        throw std::overflow_error("Gaussian-core distance outside numeric range");
    const double e_bound = pair.charge_product / std::sqrt(r2);
    const double c_bound = (e_bound + 1.12837916709551257390 * pair.charge_product * pair.gamma) / r2;
    if (!std::isfinite(e_bound) || !std::isfinite(c_bound))
        throw std::overflow_error("Gaussian-core pair outside numeric range");
}

/// Append the pair at every retained image; a site and itself keep one of each
/// opposite two.
inline void append_images(std::vector<Pair>& pairs, const Pair& base, const std::array<double, 3>& cell,
                          const std::array<int, 3>& count)
{
    for (int x = -count[0]; x <= count[0]; ++x)
    {
        for (int y = -count[1]; y <= count[1]; ++y)
        {
            for (int z = -count[2]; z <= count[2]; ++z)
            {
                if (base.atom_a == base.atom_b && !positive_half(x, y, z))
                    continue;
                Pair pair = base;
                pair.displacement[0] -= cell[0] * x;
                pair.displacement[1] -= cell[1] * y;
                pair.displacement[2] -= cell[2] * z;
                require_representable(pair);
                pairs.push_back(pair);
            }
        }
    }
}
} // namespace detail

// Only the presently admitted GPW orthorhombic cell is accepted. Periodic:
// A<B, every retained image; A=B, one positive half lattice excluding origin.
// Isolated/MT: A<B at their actual unwrapped separation, with no image wrap.
// The fixed accuracy budgets are primitive summation errors, not SCF/oracle
// comparison tolerances. They are deliberately independent of eps_default.
inline Model make_model(const std::vector<Site>& sites, const std::array<double, 3>& cell, bool periodic)
{
    constexpr double summation_budget = 1e-14; // Hartree and Bohr, for the energy, each force and the virial.
    detail::validate(sites, cell, periodic);
    Model model;
    const auto n = static_cast<double>(sites.size());
    const double pair_budget = summation_budget / std::max(1.0, n * (n + 1) / 2);
    for (int a = 0; a < static_cast<int>(sites.size()); ++a)
    {
        for (int b = a; b < static_cast<int>(sites.size()); ++b)
        {
            if ((!periodic && a == b) || sites[a].charge == 0 || sites[b].charge == 0)
                continue;
            const Pair base = detail::nearest_pair(sites, a, b, cell, periodic);
            if (!periodic)
            {
                detail::require_representable(base);
                model.pairs_.push_back(base);
                continue;
            }
            const auto range = detail::converge_images(base, cell, pair_budget);
            model.tail_.energy += range.omitted.energy;
            model.tail_.force += range.omitted.force;
            model.tail_.virial += range.omitted.virial;
            detail::append_images(model.pairs_, base, cell, range.count);
        }
    }
    return model;
}
} // namespace ATV::gaussian_core
