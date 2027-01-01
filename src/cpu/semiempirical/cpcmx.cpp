/// @file src/cpu/semiempirical/cpcmx.cpp
/// CPCM-X, J. Phys. Chem. A (2023), doi:10.1021/acs.jpca.3c04382.
/// Domain-decomposed conductor (Cancès, Maday and Stamm, JCP 139, 054111).
#include "cpcmx.h"
#include "atomiverse/core/real_harmonics.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/scf/lebedev_data.h"
#include "cpcmx_water.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace ATV::cpu::semiempirical::internal
{
namespace
{
using Vec = Conductor::Position;
using scf::lebedev::grid_110;
using scf::lebedev::Point;
constexpr double bohr = units::kAngstromInBohr;
constexpr double four_pi = 4 * std::numbers::pi;
constexpr std::size_t nodes = std::size(grid_110);
using Expansion = std::array<double, 49>;

Vec difference(const Vec& a, const Vec& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
double square(const Vec& a) { return a[0] * a[0] + a[1] * a[1] + a[2] * a[2]; }
Vec on_sphere(const Vec& a, double r, const Point& p) { return {a[0] + r * p.x, a[1] + r * p.y, a[2] + r * p.z}; }

// Regular harmonics normalized with respect to dOmega/(4 pi). Expanding
// potentials absorbs the inverse diagonal (2l+1)/(4 pi) of the single layer.
Expansion harmonics(const Vec& r)
{
    static const auto terms = [] {
        std::array<RealHarmonic, 49> result;
        std::size_t k = 0;
        for (int l = 0; l <= 6; ++l)
        {
            for (auto& polynomial : real_spherical_harmonics_normalized(l))
                result[k++] = std::move(polynomial);
        }
        return result;
    }();
    double powers[3][7]{};
    for (std::size_t d = 0; d < 3; ++d)
    {
        powers[d][0] = 1;
        for (int l = 1; l <= 6; ++l)
            powers[d][l] = powers[d][l - 1] * r[d];
    }
    Expansion result{};
    for (std::size_t k = 0; k < result.size(); ++k)
    {
        for (const auto& term : terms[k])
            result[k] += term.coeff * powers[0][term.lx] * powers[1][term.ly] * powers[2][term.lz];
        result[k] *= std::sqrt(four_pi);
    }
    return result;
}
const auto& basis()
{
    static const auto values = [] {
        std::array<Expansion, nodes> result;
        for (std::size_t k = 0; k < nodes; ++k)
        {
            const auto& p = grid_110[k];
            result[k] = harmonics({p.x, p.y, p.z});
        }
        return result;
    }();
    return values;
}

// Lebedev-Laikov degree 25 for the conductor cavity surface integral.
const auto& cavity_grid()
{
    static const auto points = [] {
        std::array<Point, 230> result{};
        std::size_t k = 0;
        auto orbit = [&](Vec v, double weight) {
            std::ranges::sort(v);
            do
            {
                for (int x : {-1, 1})
                {
                    for (int y : {-1, 1})
                    {
                        for (int z : {-1, 1})
                        {
                            if ((v[0] == 0 && x < 0) || (v[1] == 0 && y < 0) || (v[2] == 0 && z < 0))
                                continue;
                            result.at(k++) = {v[0] * x, v[1] * y, v[2] * z, weight};
                        }
                    }
                }
            } while (std::ranges::next_permutation(v).found);
        };
        auto pair = [&](double a, double b, double w) { orbit({a, b, std::sqrt(1 - a * a - b * b)}, w); };
        orbit({0., 0., 1.}, -.05522639919727325);
        const double d = 1 / std::numbers::sqrt3;
        orbit({d, d, d}, .004450274607445226);
        for (const auto& [a, w] :
             {std::pair{.4492044687397611, .004496841067921404}, std::pair{.2520419490210201, .00504915345047875},
              std::pair{.6981906658447242, .003976408018051883}, std::pair{.658740524346096, .004401400650381014},
              std::pair{.0403854405009766, .01724544350544401}})
            pair(a, a, w);
        pair(.5823842309715585, 0., .004231083095357343);
        pair(.3545877390518688, 0., .005198069864064399);
        pair(.2272181808998187, .4864661535886647, .004695720972568883);
        return result;
    }();
    return points;
}

struct Atom
{
    double radius, gamma, smd_radius, sigma, covalent; // Angstrom, scaled tensions
};
Atom parameters(int z)
{
    switch (z)
    {
    case 1:
        return {1.30 * .93069759, -.35147423, 1.20, -77.70436564, .31};
    case 6:
        return {2. * 1.11953986, -.26053405, 1.85, -44.32921125, .76};
    case 7:
        return {1.83 * 1.21082767, -.85100961, 1.89, -25.97069034, .71};
    case 8:
        return {1.72 * 1.06487129, -.38455056, 1.52, -50.70232515, .66};
    case 9:
        return {1.72 * .95536183, .02328270, 1.73, -6.43754644, .57};
    case 15:
        return {2.106 * 1.00338080, -.03236934, 2.12, 0., 1.07};
    case 16:
        return {2.16 * 1.17965821, -.25944025, 2.49, -18.13699434, 1.05};
    default:
        throw std::invalid_argument("CPCM-X: missing element parameters");
    }
}

double project(const Expansion& y, const double* x) { return std::inner_product(y.begin(), y.end(), x, 0.); }
void accumulate(double* x, double factor, const Expansion& y)
{
    for (std::size_t k = 0; k < y.size(); ++k)
        x[k] += factor * y[k];
}
} // namespace

Conductor::Conductor(std::size_t atoms)
    : n_(atoms), adjacent_(n_ * n_), starts_(n_ + 1), radii_(n_), outer_(n_), smd_(n_), offsets_(n_ + 1),
      coulomb_(n_ * n_ * nodes), rhs_(n_ * order), direct_(n_ * order), adjoint_(n_ * order), trial_(n_ * order),
      grid_(n_ * nodes), visited_(n_), ring_(n_)
{
    surface_.reserve(n_ * nodes);
    links_.reserve(n_ * nodes * std::min(n_, std::size_t{8}));
    mixer_.reset(rhs_.size(), 1.);
    basis();
    cavity_grid();
}

void Conductor::prepare(const PairList* pairs, std::span<const int> owners, double angstrom,
                        std::span<const int> numbers, std::span<const Position> xyz)
{
    if (!pairs || pairs->inum != static_cast<int>(n_) || !(pairs->cutoff * angstrom >= cutoff))
        throw std::invalid_argument("CPCM-X requires a full NeighborList covering 12 Angstrom");
    numbers_ = numbers;
    xyz_ = xyz;
    index_neighbors(*pairs, owners);
    links_.clear();
    surface_.clear();
    std::ranges::fill(direct_, 0.);
    std::ranges::fill(adjoint_, 0.);
    cavity_ = 0.;
    for (std::size_t i = 0; i < n_; ++i)
    {
        const auto p = parameters(numbers[i]);
        radii_[i] = p.radius * bohr;
        outer_[i] = radii_[i] + 2.94903643 * bohr;
        smd_[i] = p.smd_radius * bohr + .4;
    }
    for (std::size_t i = 0; i < n_; ++i)
    {
        offsets_[i] = surface_.size();
        add_sphere(i);
        // Integral of r^2 times the derivative of the cubic switching
        // polynomial over the radial shell is R^2 + width^2/5.
        const double width = .3 * bohr;
        auto area = [&](std::span<const Point> points, const std::vector<double>& radius) {
            double sum = 0.;
            for (const Point& p : points)
            {
                const auto point = on_sphere(xyz[i], radius[i], p);
                double exposed = 1.;
                neighbors(i, [&](std::size_t j) {
                    if (exposed == 0.)
                        return;
                    const double u = (std::sqrt(square(difference(point, xyz[j]))) - radius[j]) / width;
                    if (u <= -1.)
                    {
                        exposed = 0.;
                    }
                    else if (u < 1.)
                    {
                        exposed *= .5 + u * (.75 - .25 * u * u);
                    }
                });
                if (exposed > 1e-6)
                    sum += p.w * exposed;
            }
            return four_pi * sum * (radius[i] * radius[i] + width * width / 5.);
        };
        cavity_ += area(cavity_grid(), outer_) * parameters(numbers[i]).gamma * 1e-5;
        grid_[i] = area(grid_110, smd_) / (bohr * bohr);
    }
    offsets_[n_] = surface_.size();
    std::copy_n(grid_.begin(), n_, smd_.begin());
}

void Conductor::index_neighbors(const PairList& pairs, std::span<const int> owners)
{
    // The list is built before the molecular coordinates are unwrapped.
    // Fold all images back to their owner, once per central atom.
    std::ranges::fill(visited_, -1);
    std::size_t end = 0;
    for (int i = 0; i < pairs.inum; ++i)
    {
        starts_[i] = end;
        const int first = pairs.firstneigh[i];
        for (int p = first; p < first + pairs.numneigh[i]; ++p)
        {
            const int row = pairs.neighbors[p];
            if (row < 0 || (row >= pairs.inum && static_cast<std::size_t>(row) >= owners.size()))
                throw std::invalid_argument("CPCM-X requires the image owner map");
            const int j = row < pairs.inum ? row : owners[row];
            if (j < 0 || j >= pairs.inum)
                throw std::invalid_argument("CPCM-X requires a local image owner");
            if (j != i && visited_[j] != i && square(difference(xyz_[i], xyz_[j])) <= cutoff * cutoff * bohr * bohr)
            {
                adjacent_[end++] = j;
                visited_[j] = i;
            }
        }
    }
    starts_[n_] = end;
}

void Conductor::add_sphere(std::size_t i)
{
    for (std::size_t k = 0; k < nodes; ++k)
    {
        const auto& p = grid_110[k];
        auto point = on_sphere(xyz_[i], radii_[i], p);
        const auto begin = links_.size();
        double covered = 0;
        neighbors(i, [&](std::size_t j) {
            Vec r = difference(point, xyz_[j]);
            const double t2 = square(r) / (radii_[j] * radii_[j]);
            if (t2 >= 1.)
                return;
            const double h = std::min(1., (1. - std::sqrt(t2)) / .2);
            const double weight = h * h * h * (10. - h * (15. - 6. * h));
            covered += weight;
            for (double& component : r)
                component /= radii_[j];
            auto y = harmonics(r);
            for (double& coefficient : y)
                coefficient *= weight * p.w;
            if (links_.size() == links_.capacity())
                throw std::runtime_error("CPCM-X: too many overlapping spheres, check the geometry");
            links_.push_back({i * nodes + k, j * order, y});
        });
        if (covered >= 1.)
        {
            for (auto l = begin; l < links_.size(); ++l)
            {
                for (double& coefficient : links_[l].projection)
                    coefficient /= covered;
            }
            continue;
        }
        const double area = four_pi * p.w * radii_[i] * radii_[i] / (bohr * bohr);
        auto* row = coulomb_.data() + surface_.size() * n_;
        // Evaluate the molecular Coulomb potential at an exposed
        // quadrature point. This field has no real-space cutoff.
        for (std::size_t j = 0; j < n_; ++j)
            row[j] = 1. / std::sqrt(square(difference(point, xyz_[j])));
        surface_.push_back({point, i * nodes + k, p.w * (1. - covered), area, 0., 0.});
    }
}

void Conductor::solve(std::vector<double>& solution, bool transpose)
{
    mixer_.reset(rhs_.size(), 1.);
    for (int iteration = 0; iteration < 200; ++iteration)
    {
        trial_ = rhs_;
        if (transpose)
        {
            for (std::size_t k = 0; k < grid_.size(); ++k)
                grid_[k] = project(basis()[k % nodes], solution.data() + k / nodes * order);
            for (const auto& link : links_)
                accumulate(trial_.data() + link.source, grid_[link.target], link.projection);
        }
        else
        {
            std::ranges::fill(grid_, 0.);
            for (const auto& link : links_)
                grid_[link.target] += project(link.projection, solution.data() + link.source);
            for (std::size_t k = 0; k < grid_.size(); ++k)
                accumulate(trial_.data() + k / nodes * order, grid_[k], basis()[k % nodes]);
        }
        double residual = 0;
        for (std::size_t k = 0; k < trial_.size(); ++k)
            residual = std::max(residual, std::abs(trial_[k] - solution[k]));
        if (residual < 1e-10)
        {
            solution = trial_;
            return;
        }
        solution = mixer_.next(solution, trial_);
    }
    throw std::runtime_error("CPCM-X: conductor response did not converge");
}

double Conductor::polarize(std::span<const double> q, std::span<double> shift)
{
    std::ranges::fill(rhs_, 0.);
    const auto* row = coulomb_.data();
    for (auto& s : surface_)
    {
        s.potential = std::inner_product(q.begin(), q.end(), row, 0.);
        accumulate(rhs_.data() + s.site / nodes * order, -s.weight * s.potential, basis()[s.site % nodes]);
        row += n_;
    }
    solve(direct_, false);
    std::ranges::fill(rhs_, 0.);
    double energy = cavity_;
    for (std::size_t i = 0; i < n_; ++i)
    {
        rhs_[i * order] = q[i];
        energy += .5 * direct_[i * order] * q[i];
        shift[i] += .5 * direct_[i * order];
    }
    solve(adjoint_, true);
    row = coulomb_.data();
    for (auto& s : surface_)
    {
        const double charge = s.weight * project(basis()[s.site % nodes], adjoint_.data() + s.site / nodes * order);
        s.density = charge / s.area;
        for (std::size_t i = 0; i < n_; ++i)
            shift[i] -= .5 * charge * row[i];
        row += n_;
    }
    return energy;
}

// Aqueous SMD atomic surface tensions in cal/(mol Angstrom^2).
double Conductor::tension(std::size_t i) const
{
    auto contact = [&](std::size_t a, std::size_t b, double radius, double width = .3) {
        const double r = std::sqrt(square(difference(xyz_[a], xyz_[b]))) / bohr;
        return r < radius + width ? std::exp(width / (r - radius - width)) : 0.;
    };
    const auto z = numbers_[i];
    double sigma = parameters(z).sigma;
    double environment = 0.;
    neighbors(i, [&](std::size_t j) {
        const auto other = numbers_[j];
        if (z == 1 && other == 6)
            sigma += 76.79778940 * contact(i, j, 1.84);
        if (z == 6 && other == 6)
            sigma -= 1.94928804 * contact(i, j, 1.84);
        if (z == 8)
        {
            if (other == 6)
                sigma += 12.35744639 * contact(i, j, 1.33, .1);
            if (other == 7)
                sigma += 165.85557924 * contact(i, j, 1.50);
            if (other == 15)
                sigma += 12.23268205 * contact(i, j, 2.10, 0.);
        }
        if (z == 7 && other == 6)
        {
            const double bond = contact(i, j, 1.84);
            if (bond == 0.)
                return;
            double coordination = 0.;
            neighbors(j, [&](std::size_t k) {
                if (k == i)
                    return;
                const auto element = numbers_[k];
                const double radius = element == 1 ? 1.55 : (element == 15 || element == 16 ? 2.20 : 1.84);
                coordination += contact(j, k, radius);
            });
            environment += bond * coordination * coordination;
            sigma += 33.62391370 * contact(i, j, 1.225, .065);
        }
    });
    return sigma - 24.36906946 * std::pow(environment, 1.3);
}

namespace
{
bool bonded(int a, int b, const Vec& delta)
{
    const double limit = 1.15 * bohr * (parameters(a).covalent + parameters(b).covalent);
    return square(delta) <= limit * limit;
}
} // namespace

bool Conductor::cycle(std::size_t start, std::size_t prev, std::size_t atom, int depth)
{
    visited_[atom] = 1;
    bool closed = false;
    neighbors(atom, [&](std::size_t j) {
        if (closed || j == prev || visited_[j] || !bonded(numbers_[atom], numbers_[j], difference(xyz_[atom], xyz_[j])))
            return;
        closed = j == start || (depth < 11 && cycle(start, atom, j, depth + 1));
    });
    // Only the current path is off limits. A shorter path through this
    // atom can still close a fused ring within the depth limit.
    visited_[atom] = 0;
    return closed;
}

int Conductor::ring_count()
{
    std::ranges::fill(visited_, 0);
    for (std::size_t i = 0; i < n_; ++i)
    {
        ring_[i] = 0;
        neighbors(i, [&](std::size_t j) {
            if (!ring_[i] && bonded(numbers_[i], numbers_[j], difference(xyz_[i], xyz_[j])))
                ring_[i] = cycle(i, i, j, 1);
        });
    }
    int count = 0;
    for (std::size_t i = 0; i < n_; ++i)
    {
        if (!ring_[i])
            continue;
        int weight = 2;
        neighbors(i, [&](std::size_t j) {
            if (!ring_[j] && bonded(numbers_[i], numbers_[j], difference(xyz_[i], xyz_[j])))
                weight = 1;
        });
        count += weight;
    }
    return count;
}

// The ideal screening contribution is E_conductor - E_gas - eta RT.
// E_gas cancels in the solution energy. All fitted thermal and segment
// parameters use the original kcal/mol and Angstrom conventions.
double Conductor::correction()
{
    constexpr double temperature = 298.15;
    constexpr double rt = 8.314 * temperature * .000239006;
    constexpr double beta = rt / 16.58382447;
    constexpr double kcal = 627.509;
    constexpr double rav = .30880726;
    constexpr double area = 60.2295255959034;
    constexpr double mass = 2 * 1.00794075 + 15.99940492;
    const double standard = -rt * std::log(998. * (8.314 * temperature / 100.) / mass);
    double restoring = .23040291 * rt * std::log(area) - .13909842 * ring_count();
    double cds = 0.;
    double averaging = 0.;
    for (std::size_t i = 0; i < n_; ++i)
    {
        cds += smd_[i] * tension(i);
        for (std::size_t k = offsets_[i]; k < offsets_[i + 1]; ++k)
        {
            const auto& s = surface_[k];
            std::array<double, 2> numerator{};
            std::array<double, 2> denominator{};
            auto smooth = [&](std::size_t j) {
                for (std::size_t l = offsets_[j]; l < offsets_[j + 1]; ++l)
                {
                    const auto& t = surface_[l];
                    const double d2 = square(difference(s.point, t.point)) / (bohr * bohr);
                    const double r2 = t.area / std::numbers::pi;
                    // Beyond 40 Gaussian exponents the weight is below 5e-18.
                    if (d2 > 40. * (r2 + 4 * rav * rav))
                        continue;
                    for (std::size_t a = 0; a < 2; ++a)
                    {
                        const double width = r2 + (a == 0 ? 1. : 4.) * rav * rav;
                        const double w = r2 / width * std::exp(-d2 / width);
                        denominator[a] += w;
                        numerator[a] += w * t.density;
                    }
                }
            };
            smooth(i);
            neighbors(i, smooth);
            const double sigma = numerator[0] / denominator[0];
            const double orthogonal = numerator[1] / denominator[1] - .816 * sigma;
            averaging += .4 * s.area * s.potential * (sigma - s.density);
            double partition = 0.;
            for (const auto& w : water_profile)
            {
                const double sum = sigma + w.sigma;
                const double misfit = .5 * 7540.06830745 * sum * (sum - 1.26119686 * (orthogonal + w.orthogonal));
                const double hb = 15813.08917624 * std::max(0., std::max(sigma, w.sigma) - .00845974) *
                                  std::min(0., std::min(sigma, w.sigma) + .00845974);
                partition += w.activity * std::exp(-(misfit + hb) / beta);
            }
            if (!(partition > 0.) || !std::isfinite(partition))
                throw std::runtime_error("CPCM-X: invalid segment partition function");
            restoring -= beta * s.area * std::log(partition);
        }
    }
    return averaging + (restoring + standard + 10.60951107 * rt + cds / 1000.) / kcal;
}
} // namespace ATV::cpu::semiempirical::internal
