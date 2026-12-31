/// @file cpu/multiscale/internal/slab_elasticity.cpp
#include "atomiverse/cpu/multiscale/internal/slab_elasticity.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>

#include "atomiverse/cpu/finite_element/element.h"
#include "atomiverse/cpu/finite_element/weak_form.h"

namespace ATV::cpu::multiscale::internal
{

SlabElasticity::SlabElasticity(std::span<const double> beta, int ny, int nz, double blend, double longitudinal,
                               double transverse)
    : ny_(ny), nz_(nz), longitudinal_(longitudinal), transverse_(transverse)
{
    if (ny < 2 || ny > 12 || nz < 2 || nz > 12 || beta.empty() || beta.size() > 136)
        throw std::invalid_argument("SlabElasticity: expected 1 to 136 layers and transverse sizes in [2, 12]");
    for (double fraction : beta)
    {
        if (!(fraction >= 1e-5 && fraction <= 1))
            throw std::invalid_argument("SlabElasticity: expected solid fractions in [1e-5, 1]");
    }
    if (!(blend >= 0 && blend <= 4 && longitudinal >= 0 && longitudinal <= 1 && transverse >= 0 && transverse <= .5))
    {
        throw std::invalid_argument(
            "SlabElasticity: expected blend in [0, 4] and curvature weights in [0, 1], [0, .5]");
    }

    // Integrate before identifying periodic nodes. E = 5/2, ν = 1/4 give λ = μ = 1.
    const fem::LinearHexahedron hex;
    const fem::Elasticity material(2.5, .25);
    std::array<Vec3, 8> position;
    for (int a = 0; a < 8; ++a)
        position[a] = hex.nodes()[a] * 2;
    std::array<double, std::size_t{24} * 24> stiffness{};
    if (!fem::integrate(hex, position, [&](std::span<const Vec3> gradient, double volume) {
            material.add(gradient, volume, stiffness);
        }))
        throw std::logic_error("SlabElasticity: invalid reference cube");

    // For λ = μ each 3 × 3 block is symmetric. Rigid translations give
    // zero block row sums, so only −K_ab for a < b is needed. Lattice
    // springs add h b bᵀ / 4 on edges and face diagonals only (h = 2).
    int pair = 0;
    for (int a = 0; a < 8; ++a)
    {
        for (int b = a + 1; b < 8; ++b)
        {
            const Vec3 edge = hex.nodes()[b] - hex.nodes()[a];
            auto& block = blocks_[pair++];
            for (int i = 0; i < 3; ++i)
            {
                for (int j = 0; j < 3; ++j)
                {
                    const double lattice = edge.norm_squared() < 3 ? .5 * edge[i] * edge[j] : 0;
                    const double elastic = -stiffness[(3 * a + i) * 24 + 3 * b + j];
                    block[3 * i + j] = (1 - blend) * elastic + blend * lattice;
                }
            }
        }
    }

    // Four adjacent cells on each side, each contributing h³/8 times beta.
    beta_.assign(beta.begin(), beta.end());
    mass_.reserve((beta.size() + 1) * ny * nz);
    for (std::size_t x = 0; x <= beta.size(); ++x)
    {
        const double left = x == 0 ? 0. : beta[x - 1];
        const double right = x == beta.size() ? 0. : beta[x];
        mass_.insert(mass_.end(), static_cast<std::size_t>(ny) * nz, 4 * (left + right));
    }
    work_.resize(mass_.size());
}

double SlabElasticity::cell_energy(std::span<const Vec3> displacement, int x, int n, int dy, int dz)
{
    const int plane = ny_ * nz_;
    // VTK corner order of LinearHexahedron.
    const int nodes[] = {n,      n + plane,      n + plane + dy,      n + dy,
                         n + dz, n + plane + dz, n + plane + dy + dz, n + dy + dz};
    double cell = 0;
    int pair = 0;
    for (int a = 0; a < 8; ++a)
    {
        for (int b = a + 1; b < 8; ++b)
        {
            const int p = nodes[a];
            const int q = nodes[b];
            const Vec3 d = displacement[q] - displacement[p];
            const auto& block = blocks_[pair++];
            for (int i = 0; i < 3; ++i)
            {
                const double f = beta_[x] * (block[std::size_t{3} * i] * d.x() + block[3 * i + 1] * d.y() +
                                             block[3 * i + 2] * d.z());
                work_[p][i] += f;
                work_[q][i] -= f;
                cell += d[i] * f;
            }
        }
    }
    return .5 * cell;
}

void SlabElasticity::add_curvature(std::span<const Vec3> displacement, int n, int axis, int prev, int next,
                                   double weight, long double& energy)
{
    for (int i = 0; i < 3; ++i)
    {
        const double d = (displacement[prev][i] - displacement[n][i]) + (displacement[next][i] - displacement[n][i]);
        const double f = 2 * weight * (i == axis ? longitudinal_ : transverse_) * d;
        work_[prev][i] -= f;
        work_[n][i] += 2 * f;
        work_[next][i] -= f;
        energy += .5 * d * f;
    }
}

double SlabElasticity::evaluate(std::span<const Vec3> displacement, std::span<Vec3> force)
{
    if (displacement.size() != mass_.size() || force.size() != mass_.size())
        throw std::invalid_argument("SlabElasticity: expected one displacement and one force per node");
    const std::less<> before;
    if (before(displacement.data(), force.data() + force.size()) &&
        before(force.data(), displacement.data() + displacement.size()))
        throw std::invalid_argument("SlabElasticity: expected disjoint displacement and force spans");
    const auto finite = [](const Vec3& v) {
        return std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z());
    };
    if (!std::ranges::all_of(displacement, finite))
        throw std::invalid_argument("SlabElasticity: nonfinite displacement");

    std::ranges::fill(work_, Vec3::zeros());
    const int plane = ny_ * nz_;
    long double energy = 0;
    for (int x = 0; x <= static_cast<int>(beta_.size()); ++x)
    {
        for (int y = 0; y < ny_; ++y)
        {
            for (int z = 0; z < nz_; ++z)
            {
                const int n = x * plane + y * nz_ + z;
                const int dy = y + 1 == ny_ ? nz_ - plane : nz_;
                const int dz = z + 1 == nz_ ? 1 - nz_ : 1;
                if (x < static_cast<int>(beta_.size()))
                {
                    energy += cell_energy(displacement, x, n, dy, dz);
                }

                if (longitudinal_ == 0 && transverse_ == 0)
                    continue;
                // Apply [1, −2, 1] and its transpose, counting both neighbours
                // even if the period is two and they map to the same node.
                if (x > 0 && x < static_cast<int>(beta_.size()))
                    add_curvature(displacement, n, 0, n - plane, n + plane, std::min(beta_[x - 1], beta_[x]), energy);
                const double weight = mass_[n] / 8; // mean fraction, zero exterior
                add_curvature(displacement, n, 1, n - nz_ + (y == 0 ? plane : 0), n + dy, weight, energy);
                add_curvature(displacement, n, 2, n - 1 + (z == 0 ? nz_ : 0), n + dz, weight, energy);
            }
        }
    }

    const auto result = static_cast<double>(energy);
    if (!std::isfinite(result) || !std::ranges::all_of(work_, finite))
        throw std::overflow_error("SlabElasticity: nonfinite energy or force");
    std::ranges::copy(work_, force.begin());
    return result;
}

} // namespace ATV::cpu::multiscale::internal
