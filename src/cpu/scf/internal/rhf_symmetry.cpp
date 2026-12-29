/// @file cpu/scf/internal/rhf_symmetry.cpp
/// @brief Character projection for the real subgroups of D2h.
#include "atomiverse/cpu/scf/internal/rhf_symmetry.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf::internal
{
namespace
{
// Each bit flips one coordinate (x,y,z). A character is the parity
// of a representative monomial restricted to the group's operations.
struct Group
{
    std::vector<int> operations;
    std::vector<std::pair<std::string, int>> characters;
};
const Group& point_group(const std::string& name)
{
    static const std::map<std::string, Group> groups{
        {"C1", {{0}, {{"A", 0}}}},
        {"Ci", {{0, 7}, {{"Ag", 0}, {"Au", 7}}}},
        {"Cs", {{0, 4}, {{"A'", 0}, {"A\"", 4}}}},
        {"C2", {{0, 3}, {{"A", 0}, {"B", 1}}}},
        {"C2h", {{0, 3, 7, 4}, {{"Ag", 0}, {"Bg", 5}, {"Au", 4}, {"Bu", 1}}}},
        {"C2v", {{0, 3, 1, 2}, {{"A1", 0}, {"A2", 3}, {"B1", 1}, {"B2", 2}}}},
        {"D2", {{0, 6, 5, 3}, {{"A", 0}, {"B1", 3}, {"B2", 5}, {"B3", 6}}}},
        {"D2h",
         {{0, 6, 5, 3, 7, 1, 2, 4},
          {{"Ag", 0}, {"B1g", 3}, {"B2g", 5}, {"B3g", 6}, {"Au", 7}, {"B1u", 4}, {"B2u", 2}, {"B3u", 1}}}}};
    auto it = groups.find(name);
    if (it == groups.end())
    {
        throw std::invalid_argument("Unsupported RHF symmetry group: " + name);
    }
    return it->second;
}

using Axes = std::array<Vec3, 3>;
const Axes lab{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
std::vector<Vec3> candidate_axes(const Axes& principal, const std::vector<Vec3>& r,
                                 const std::vector<native::Atom>& atoms)
{
    const int n = static_cast<int>(atoms.size());
    std::vector<Vec3> directions(principal.begin(), principal.end());
    for (int i = 0; i < n; ++i)
    {
        for (int j = i; j < n; ++j)
        {
            if (atoms[i].Z == atoms[j].Z)
            {
                for (int sign : {1, -1})
                {
                    Vec3 d;
                    for (int k = 0; k < 3; ++k)
                    {
                        d[k] = r[i][k] + sign * r[j][k];
                    }
                    if (d.norm() > 1e-10 && std::ranges::none_of(directions, [&](auto& v) {
                            return std::abs(d.normalized().dot(v)) > 1 - 1e-14;
                        }))
                    {
                        directions.push_back(d.normalized());
                    }
                }
            }
        }
    }
    return directions;
}
// Test actual bijections, including the effective nuclear charge. A
// unique match at each site also fixes the action on stabilizers.
struct Geometry
{
    Axes axes = lab;
    std::array<std::vector<int>, 8> image;
    bool matches(const Axes& trial, const Group& group, const std::vector<native::Atom>& atoms,
                 const std::vector<Vec3>& r)
    {
        const int n = static_cast<int>(atoms.size());
        for (int op : group.operations)
        {
            auto& map = image[op];
            map.assign(n, -1);
            std::vector<bool> used(n);
            for (int i = 0; i < n; ++i)
            {
                auto p = r[i];
                for (int k = 0; k < 3; ++k)
                {
                    if (op & (1 << k))
                    {
                        const double d = 2 * r[i].dot(trial[k]);
                        for (int a = 0; a < 3; ++a)
                        {
                            p[a] -= d * trial[k][a];
                        }
                    }
                }
                for (int j = 0; j < n; ++j)
                {
                    if (atoms[i].Z != atoms[j].Z)
                    {
                        continue;
                    }
                    Vec3 diff;
                    for (int k = 0; k < 3; ++k)
                    {
                        diff[k] = p[k] - r[j][k];
                    }
                    if (diff.norm_squared() > 1e-16)
                    {
                        continue;
                    }
                    if (used[j] || map[i] != -1)
                    {
                        return false;
                    }
                    used[j] = true;
                    map[i] = j;
                }
                if (map[i] < 0)
                {
                    return false;
                }
            }
        }
        for (int a : group.operations)
        {
            for (int b : group.operations)
            {
                for (int i = 0; i < n; ++i)
                {
                    if (image[a][image[b][i]] != image[a ^ b][i])
                    {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    Geometry(const IntegralView& ints, const Group& group)
    {
        const auto& atoms = ints.atoms;
        const int n = static_cast<int>(atoms.size());
        std::vector<Vec3> r(n);
        Vec3 center = Vec3::zeros();
        for (const auto& atom : atoms)
        {
            for (int k = 0; k < 3; ++k)
            {
                center[k] += atom.pos[k] / n;
            }
        }
        for (int i = 0; i < n; ++i)
        {
            for (int k = 0; k < 3; ++k)
            {
                r[i][k] = atoms[i].pos[k] - center[k];
            }
        }
        auto accept = [&](const Axes& trial) {
            if (!matches(trial, group, atoms, r))
            {
                return false;
            }
            axes = trial;
            return true;
        };
        if (accept(lab))
        {
            return;
        }
        RealMatrix moment = xt::zeros<double>({3, 3});
        for (auto& p : r)
        {
            for (int i = 0; i < 3; ++i)
            {
                for (int j = 0; j < 3; ++j)
                {
                    moment(i, j) += p[i] * p[j];
                }
            }
        }
        auto [values, u] = xt::linalg::eigh(moment);
        Axes principal{};
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                principal[i][j] = u(j, i);
            }
        }
        auto permutations = [&](const Axes& a) {
            // Prefer the molecular yz plane for C2v and xy for D2h.
            if (group.operations.size() == 8 && accept({a[2], a[1], a[0]}))
            {
                return true;
            }
            std::array<int, 3> order{0, 1, 2};
            do
            {
                if (accept({a[order[0]], a[order[1]], a[order[2]]}))
                {
                    return true;
                }
            } while (std::ranges::next_permutation(order).found);
            return false;
        };
        if (permutations(principal))
        {
            return;
        }
        // In a degenerate eigenspace a mirror normal is a difference
        // of equivalent sites, and a twofold axis bisects a site pair.
        if (std::min(values(1) - values(0), values(2) - values(1)) < 1e-8 * std::max(1., values(2)))
        {
            const auto directions = candidate_axes(principal, r, atoms);
            for (const auto& a : directions)
            {
                for (const auto& b : directions)
                {
                    Vec3 normal = a.cross(b);
                    if (normal.norm() > 1e-10 && permutations({normal.normalized(), a, normal.normalized().cross(a)}))
                    {
                        return;
                    }
                }
            }
        }
        throw std::invalid_argument("Geometry does not realize the requested RHF symmetry");
    }
};

// Expand products of local linear forms in lab monomials. The radial
// normalization is common to all Cartesian components of a shell.
// For spherical shells solve T R_s = R_cart T in the harmonic subspace.
RealMatrix rotation(const Axes& axes, int l, const RealMatrix& t)
{
    const int n = n_cart_of(l);
    if (l == 0 || (axes[0].x() == 1. && axes[1].y() == 1. && axes[2].z() == 1.))
    {
        return xt::eye<double>(t.size() == 0 ? n : static_cast<int>(t.shape(1)));
    }
    int powers[kMaxNCart][3];
    fill_cart_comps(l, powers);
    RealMatrix rot = xt::zeros<double>({n, n});
    for (int j = 0; j < n; ++j)
    {
        std::map<std::array<int, 3>, double> poly{{{}, 1.}};
        for (int a = 0; a < 3; ++a)
        {
            for (int p = 0; p < powers[j][a]; ++p)
            {
                std::map<std::array<int, 3>, double> next;
                for (const auto& [key, value] : poly)
                {
                    for (int k = 0; k < 3; ++k)
                    {
                        auto idx = key;
                        ++idx[k];
                        next[idx] += value * axes[a][k];
                    }
                }
                poly.swap(next);
            }
        }
        for (int i = 0; i < n; ++i)
        {
            std::array<int, 3> key{};
            std::copy_n(powers[i], 3, key.begin());
            rot(i, j) = poly[key];
        }
    }
    if (t.size() == 0)
    {
        return rot;
    }
    const auto tt = xt::transpose(t);
    return xt::linalg::solve(xt::linalg::dot(tt, t), xt::linalg::dot(tt, xt::linalg::dot(rot, t)));
}

// Every monomial in a real solid harmonic has the same parity
// along each axis, so any nonzero row gives its character.
int component_parity(int j, const int powers[][3], const RealMatrix& transform)
{
    int row = j;
    if (transform.size() != 0)
    {
        row = 0;
        const int n = static_cast<int>(transform.shape(0));
        while (row < n && transform(row, j) == 0)
        {
            ++row;
        }
        if (row == n)
        {
            throw std::logic_error("Empty spherical harmonic");
        }
    }
    int parity = 0;
    for (int k = 0; k < 3; ++k)
    {
        parity |= (powers[row][k] % 2) << k;
    }
    return parity;
}

void add_column(auto& basis, const Group& group, const Geometry& geometry, int a, int parity, int character,
                const std::vector<int>& ao, int offset, const RealMatrix& rot, int j)
{
    const int m = static_cast<int>(rot.shape(0));
    std::map<int, int> weights;
    for (int op : group.operations)
    {
        const auto bits = static_cast<unsigned>(op & (parity ^ character));
        weights[geometry.image[op][a]] += std::popcount(bits) % 2 ? -1 : 1;
    }
    double norm2 = 0;
    for (auto [site, w] : weights)
    {
        norm2 += w * w;
    }
    if (norm2 == 0)
    {
        return;
    }
    auto& column = basis.emplace_back();
    for (auto [site, w] : weights)
    {
        for (int i = 0; i < m; ++i)
        {
            if (w != 0 && rot(i, j) != 0)
            {
                column.emplace_back(ao[site] + offset + i, rot(i, j) * w / std::sqrt(norm2));
            }
        }
    }
}

double element(const auto& left, const RealMatrix& a, const auto& right)
{
    double value = 0;
    for (auto [j, y] : right)
    {
        for (auto [i, x] : left)
        {
            value += x * y * a(i, j);
        }
    }
    return value;
}
} // namespace

RhfSymmetry::RhfSymmetry(std::string group, Counts fixed) : group_(std::move(group)), fixed_(std::move(fixed))
{
    const auto& chars = point_group(group_).characters;
    for (const auto& [name, count] : fixed_)
    {
        if (count < 0 || count % 2 || std::ranges::none_of(chars, [&](const auto& p) { return p.first == name; }))
        {
            throw std::invalid_argument("RHF symmetry requires a valid irrep and nonnegative even electron count: " +
                                        name);
        }
    }
}

void RhfSymmetry::check_blocks(const RealMatrix& matrix) const
{
    for (double value : matrix)
    {
        if (!std::isfinite(value))
        {
            throw std::invalid_argument("Nonfinite RHF symmetry input");
        }
    }
    for (size_t i = 0; i < blocks_.size(); ++i)
    {
        for (size_t j = 0; j < i; ++j)
        {
            for (const auto& a : blocks_[i].basis)
            {
                for (const auto& b : blocks_[j].basis)
                {
                    if (std::abs(element(a, matrix, b)) > 1e-8)
                    {
                        throw std::invalid_argument("RHF symmetry broken by integrals or initial density");
                    }
                }
            }
        }
    }
}

void RhfSymmetry::check_seed(const RealMatrix& density, const RealMatrix& overlap) const
{
    check_blocks(xt::linalg::dot(overlap, xt::linalg::dot(density, overlap)));
}

void RhfSymmetry::project_orbits(const IntegralView& ints)
{
    const auto& group = point_group(group_);
    const Geometry geometry(ints, group);
    blocks_.clear();
    blocks_.resize(group.characters.size());
    for (size_t b = 0; b < blocks_.size(); ++b)
    {
        blocks_[b].name = group.characters[b].first;
    }

    // One representative per orbit. On a fixed site repeated images
    // cancel or reinforce. Sum chi(R) D(R) before normalizing so a
    // stabilizer never contributes redundant columns.
    const int atoms = static_cast<int>(ints.atoms.size());
    std::vector<int> cart(atoms + 1);
    std::vector<int> ao(atoms + 1);
    for (int site : ints.shell_atom)
    {
        ++cart[site + 1];
    }
    std::partial_sum(cart.begin(), cart.end(), cart.begin());
    for (int a = 0; a < atoms; ++a)
    {
        ao[a + 1] = ao[a];
        for (int s = cart[a]; s < cart[a + 1];)
        {
            int l = ints.shells[s].l;
            ao[a + 1] += ints.spherical() ? 2 * l + 1 : n_cart_of(l);
            s += n_cart_of(l);
        }
    }
    if (ao.back() != ints.n_basis)
    {
        throw std::logic_error("Inconsistent symmetry AO count");
    }
    std::vector<bool> seen(atoms);
    for (int a = 0; a < atoms; ++a)
    {
        if (seen[a])
        {
            continue;
        }
        for (int op : group.operations)
        {
            int target = geometry.image[op][a];
            seen[target] = true;
            if (cart[a + 1] - cart[a] != cart[target + 1] - cart[target] ||
                !std::equal(ints.shell_data.begin() + cart[a], ints.shell_data.begin() + cart[a + 1],
                            ints.shell_data.begin() + cart[target]))
            {
                throw std::invalid_argument("Symmetry-related sites need identical basis functions");
            }
        }
        int offset = 0;
        for (int s = cart[a]; s < cart[a + 1];)
        {
            const int l = ints.shells[s].l;
            const int n = n_cart_of(l);
            const int m = ints.spherical() ? 2 * l + 1 : n;
            int powers[kMaxNCart][3];
            fill_cart_comps(l, powers);
            RealMatrix t;
            if (ints.spherical())
            {
                t.resize({static_cast<size_t>(n), static_cast<size_t>(m)});
                for (int i = 0; i < n; ++i)
                {
                    for (int j = 0; j < m; ++j)
                    {
                        t(i, j) = ints.c2s(s + i, ao[a] + offset + j);
                    }
                }
            }
            const RealMatrix rot = rotation(geometry.axes, l, t);
            for (int j = 0; j < m; ++j)
            {
                const int parity = component_parity(j, powers, t);
                for (size_t b = 0; b < blocks_.size(); ++b)
                {
                    add_column(blocks_[b].basis, group, geometry, a, parity, group.characters[b].second, ao, offset,
                               rot, j);
                }
            }
            s += n;
            offset += m;
        }
    }
}
RealMatrix RhfSymmetry::prepare(const IntegralView& ints, double cutoff)
{
    project_orbits(ints);
    const RealMatrix overlap = ints.S;
    check_blocks(overlap);
    check_blocks(ints.Hcore);
    int total = 0;
    for (auto& b : blocks_)
    {
        const int n = static_cast<int>(b.basis.size());
        if (n == 0)
        {
            continue;
        }
        b.projected.resize({static_cast<size_t>(n), static_cast<size_t>(n)});
        for (int j = 0; j < n; ++j)
        {
            for (int i = 0; i < n; ++i)
            {
                b.projected(i, j) = element(b.basis[i], overlap, b.basis[j]);
            }
        }
        // Unlike a full-space CanonicalOrth a whole irrep may vanish.
        auto [s, u] = xt::linalg::eigh(b.projected);
        int start = 0;
        while (start < n && s(start) < cutoff)
        {
            ++start;
        }
        const int m = n - start;
        if (!m)
        {
            continue;
        }
        if (!(s(start) > 0))
        {
            throw std::invalid_argument("Singular RHF symmetry block");
        }
        b.rank = m;
        total += m;
        b.x.resize({static_cast<size_t>(n), static_cast<size_t>(m)});
        b.temp.resize({static_cast<size_t>(n), static_cast<size_t>(m)});
        b.vectors.resize({static_cast<size_t>(m), static_cast<size_t>(m)});
        b.values.resize({static_cast<size_t>(m)});
        b.work.resize(34 * static_cast<size_t>(m));
        for (int j = 0; j < m; ++j)
        {
            for (int i = 0; i < n; ++i)
            {
                b.x(i, j) = u(i, start + j) / std::sqrt(s(start + j));
            }
        }
    }
    free_pairs_ = ints.n_occ();
    int available = total;
    for (const auto& [name, count] : fixed_)
    {
        auto it = std::ranges::find_if(blocks_, [&](const auto& b) { return name == b.name; });
        if (it->rank == 0 || count / 2 > it->rank || count / 2 > free_pairs_)
        {
            throw std::invalid_argument("Absent or overfilled RHF irrep: " + name);
        }
        available -= it->rank;
        free_pairs_ -= count / 2;
    }
    if (total == 0 || free_pairs_ > available)
    {
        throw std::invalid_argument("Insufficient free RHF symmetry orbitals");
    }
    order_.resize(total);
    RealMatrix x = xt::zeros<double>({ints.n_basis, total});
    int col = 0;
    for (auto& b : blocks_)
    {
        for (int j = 0; j < b.rank; ++j, ++col)
        {
            for (size_t i = 0; i < b.basis.size(); ++i)
            {
                for (auto [row, w] : b.basis[i])
                {
                    x(row, col) += w * b.x(i, j);
                }
            }
        }
    }
    return x;
}

// Sparse B costs O(g^2 n_b^2) per aligned block of size n_b for a group
// of order g. Only the local canonical solve costs O(n_b^3). The final
// scatter retains the driver convention of occupied columns first.
void RhfSymmetry::solve(const RealMatrix& fock, RealVector& energies, RealMatrix& coefficients)
{
    using linalg::internal::gemm;
    size_t next = 0;
    for (int k = 0; k < static_cast<int>(blocks_.size()); ++k)
    {
        auto& b = blocks_[k];
        const int n = static_cast<int>(b.basis.size());
        const int m = b.rank;
        if (!m)
        {
            continue;
        }
        for (int j = 0; j < n; ++j)
        {
            for (int i = 0; i <= j; ++i)
            {
                b.projected(i, j) = b.projected(j, i) = element(b.basis[i], fock, b.basis[j]);
            }
        }
        gemm('N', 'N', n, m, n, 1, b.projected.data(), n, b.x.data(), n, 0, b.temp.data(), n);
        gemm('T', 'N', m, m, n, 1, b.x.data(), n, b.temp.data(), n, 0, b.vectors.data(), m);
        int info = 0;
        const int lw = static_cast<int>(b.work.size());
        dsyev_("V", "L", &m, b.vectors.data(), &m, b.values.data(), b.work.data(), &lw, &info);
        if (info)
        {
            throw std::runtime_error("RHF symmetry eigensolve failed");
        }
        gemm('N', 'N', n, m, m, 1, b.x.data(), n, b.vectors.data(), m, 0, b.temp.data(), n);
        const auto fixed = fixed_.find(b.name);
        for (int i = 0; i < m; ++i)
        {
            order_[next++] = {k, i, std::nearbyint(b.values(i) * 1e9), fixed != fixed_.end() && i < fixed->second / 2};
        }
    }
    auto ascending = [](const Orbital& a, const Orbital& b) {
        return std::tie(a.key, a.block, a.index) < std::tie(b.key, b.block, b.index);
    };
    std::ranges::sort(order_, ascending);
    int pairs = free_pairs_;
    for (auto& o : order_)
    {
        if (pairs > 0 && !fixed_.contains(blocks_[o.block].name))
        {
            o.occupied = true;
            --pairs;
        }
    }
    energies.resize({order_.size()});
    coefficients.resize({fock.shape(0), order_.size()});
    coefficients.fill(0);
    size_t col = 0;
    for (bool occupied : {true, false})
    {
        for (const auto& o : order_)
        {
            if (o.occupied == occupied)
            {
                const auto& b = blocks_[o.block];
                energies(col) = b.values(o.index);
                for (size_t i = 0; i < b.basis.size(); ++i)
                {
                    for (auto [row, w] : b.basis[i])
                    {
                        coefficients(row, col) += w * b.temp(i, o.index);
                    }
                }
                ++col;
            }
        }
    }
}

RhfSymmetry::Counts RhfSymmetry::populations() const
{
    Counts counts;
    for (const auto& o : order_)
    {
        counts[blocks_[o.block].name] += o.occupied ? 2 : 0;
    }
    return counts;
}
std::vector<std::string> RhfSymmetry::labels() const
{
    std::vector<std::string> result;
    for (bool occupied : {true, false})
    {
        for (const auto& o : order_)
        {
            if (o.occupied == occupied)
            {
                result.push_back(blocks_[o.block].name);
            }
        }
    }
    return result;
}
RealMatrix RhfSymmetry::projector(const std::string& name, bool occupied_only, const RealMatrix& coefficients,
                                  const RealMatrix& overlap) const
{
    if (!populations().contains(name))
    {
        throw std::invalid_argument("Absent RHF irrep: " + name);
    }
    RealMatrix density = xt::zeros<double>(overlap.shape());
    size_t col = 0;
    for (bool occupied : {true, false})
    {
        for (const auto& o : order_)
        {
            if (o.occupied == occupied)
            {
                if ((occupied || !occupied_only) && blocks_[o.block].name == name)
                {
                    for (size_t j = 0; j < overlap.shape(0); ++j)
                    {
                        for (size_t i = 0; i < overlap.shape(0); ++i)
                        {
                            density(i, j) += coefficients(i, col) * coefficients(j, col);
                        }
                    }
                }
                ++col;
            }
        }
    }
    return xt::linalg::dot(density, overlap);
}
} // namespace ATV::cpu::scf::internal
