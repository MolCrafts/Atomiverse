/// @file cpu/multiscale/internal/modal_projection.cpp
#include "atomiverse/cpu/multiscale/internal/modal_projection.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace ATV::cpu::multiscale::internal
{
namespace
{
bool finite(const Vec3& v) { return std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z()); }
} // namespace

// For linear interpolation P, PᵀP is the periodic stencil [1/4, 3/2, 1/4].
// Its real Fourier basis V gives orthonormal atom columns U = PV / sqrt(s).
ModalProjection::Axis::Axis(int fine) : n(fine / 2)
{
    if (fine < 4 || fine > 24 || fine % 2)
        throw std::invalid_argument("ModalProjection: expected even transverse sizes in [4, 24]");
    atom.resize(static_cast<std::size_t>(n) * fine);
    node.resize(static_cast<std::size_t>(n) * n);
    eigen.resize(n);
    for (int k = 0; k < n; ++k)
    {
        const int freq = std::min(k, n - k);
        const double theta = 2 * std::numbers::pi * freq / n;
        const double amplitude = std::sqrt((freq == 0 || 2 * freq == n ? 1. : 2.) / n);
        eigen[k] = 1.5 + .5 * std::cos(theta);
        const double scale = std::sqrt(eigen[k]);
        const auto v = [&](int j) { return amplitude * (k == freq ? std::cos(theta * j) : std::sin(theta * j)); };
        for (int j = 0; j < n; ++j)
        {
            node[k * n + j] = scale * v(j);
            atom[k * fine + 2 * j] = v(j) / scale;
            atom[k * fine + 2 * j + 1] = .5 * (v(j) + v((j + 1) % n)) / scale;
        }
    }
}

// Entry of UᵀP formed from the stored coefficients, including both neighbours.
long double ModalProjection::Axis::restricted(int mode, int node_index) const
{
    const int start = mode * 2 * n;
    const int j = 2 * node_index;
    return atom[start + j] + .5L * atom[start + (j + 2 * n - 1) % (2 * n)] + .5L * atom[start + j + 1];
}

ModalProjection::ModalProjection(std::span<const double> alpha, int ny, int nz)
    : y_(ny), z_(nz), modes_(y_.n * z_.n), weights_(axial_weights(alpha)), field_(std::size_t{26} * modes_),
      impulse_(std::size_t{26} * modes_), work_(std::size_t{2} * modes_), physical_(std::size_t{77} * modes_),
      stencil_(modes_)
{
    // In each mode the node field is scaled by sqrt(s), so its effective
    // mass is m/s. Repeated eigenvalues share the same axial decomposition.
    std::vector<double> spectrum;
    std::vector<GroupProjection::Bounds> bounds;
    for (double sy : y_.eigen)
    {
        for (double sz : z_.eigen)
        {
            const double s = sy * sz;
            const auto it = std::ranges::find(spectrum, s);
            index_.push_back(static_cast<int>(it - spectrum.begin()));
            if (it == spectrum.end())
            {
                spectrum.push_back(s);
                auto mass = weights_.node_mass;
                for (double& m : mass)
                    m /= s;
                bounds.emplace_back();
                blocks_.push_back(GroupProjection(weights_.atom_mass, mass, weights_.interpolation,
                                                  weights_.test_weight, &bounds.back()));
            }
        }
    }
    check_bounds(bounds);

    for (int j = 0; j < y_.n; ++j)
    {
        for (int k = 0; k < z_.n; ++k)
        {
            auto& stencil = stencil_[j * z_.n + k];
            for (int a = -1; a <= 1; ++a)
            {
                for (int b = -1; b <= 1; ++b)
                {
                    const int p = 3 * a + b + 4;
                    stencil.atoms[p] = ((2 * j + a + ny) % ny) * nz + (2 * k + b + nz) % nz;
                    stencil.nodes[p] = ((j + a + y_.n) % y_.n) * z_.n + (k + b + z_.n) % z_.n;
                }
            }
        }
    }
}

void ModalProjection::check_bounds(std::span<const GroupProjection::Bounds> bounds) const
{
    constexpr double eps = std::numeric_limits<double>::epsilon();
    double smallest = std::numeric_limits<double>::max();
    double largest = 0;
    // A = Uᵀ, B = sqrt(s) Vᵀ. Bound each physical row before summing
    // modes, using the largest absolute row sum within each axial block.
    std::vector<long double> gain(std::size_t{5} * modes_);
    std::vector<long double> defect(std::size_t{5} * modes_);
    std::vector<long double> scatter_row(std::size_t{5} * modes_);
    for (int p = 0; p < y_.n; ++p)
    {
        for (int q = 0; q < z_.n; ++q)
        {
            const auto& block = bounds[index_[p * z_.n + q]];
            const double s = y_.eigen[p] * z_.eigen[q];
            // The physical constraint in this basis is sqrt(s) times the axial one.
            smallest = std::min(smallest, std::sqrt(s) * block.smallest);
            largest = std::max(largest, std::sqrt(s) * block.largest);

            long double a = 0;
            long double b = 0;
            long double mismatch = 0;
            for (int j = 0; j < 2 * y_.n; ++j)
            {
                for (int k = 0; k < 2 * z_.n; ++k)
                {
                    const long double u = y_.atom[2 * p * y_.n + j];
                    const auto entry = std::abs(u * z_.atom[2 * q * z_.n + k]);
                    scatter_row[j * 2 * z_.n + k] = entry;
                    a += entry;
                }
            }
            for (int j = 0; j < y_.n; ++j)
            {
                for (int k = 0; k < z_.n; ++k)
                {
                    const long double v = y_.node[p * y_.n + j];
                    const auto entry = v * z_.node[q * z_.n + k];
                    // The block returns an impulse for m/s, not for m.
                    scatter_row[4 * modes_ + j * z_.n + k] = std::abs(entry) / s;
                    b += std::abs(entry);
                    mismatch += std::abs(y_.restricted(p, j) * z_.restricted(q, k) - entry);
                }
            }
            // On a compatible field, AP differs from B by the stored
            // transform error. Hx has unit row sums and nonnegative weights.
            for (int r = 0; r < 5 * modes_; ++r)
            {
                gain[r] += scatter_row[r] * std::max(a, b) * block.gain;
                defect[r] += scatter_row[r] * (b * block.defect + mismatch * block.gain);
            }
        }
    }
    if (!(smallest > (1e-5 + 8 * eps * (std::size_t{77} * modes_)) * largest))
        throw std::invalid_argument("ModalProjection: ill-conditioned whole-layer constraints");

    // Each interior row touches 27 atoms and up to 27 nodes. Count
    // coincident periodic neighbours once when measuring support.
    const int support = 27 + 3 * std::min(3, y_.n) * std::min(3, z_.n);
    const auto limit = std::min(1e5, 1e-10 / (eps * support));
    for (int r = 0; r < 5 * modes_; ++r)
    {
        if (!(gain[r] <= limit))
            throw std::invalid_argument("ModalProjection: excessive physical amplification");
        if (!(defect[r] <= 1e-10))
            throw std::invalid_argument("ModalProjection: inaccurate reproduction of compatible fields");
    }
}

void ModalProjection::check_fields(std::span<const Vec3> atoms, std::span<const Vec3> nodes) const
{
    if (atoms.size() != std::size_t{68} * modes_ || nodes.size() != std::size_t{9} * modes_)
        throw std::invalid_argument("ModalProjection: expected one vector per atom and node");
    for (auto field : {atoms, nodes})
    {
        if (!std::ranges::all_of(field, finite))
            throw std::invalid_argument("ModalProjection: nonfinite input field");
    }
}

// Tensor-product transforms. Scratch holds only a half-sized transverse plane.
void ModalProjection::transform(std::span<const Vec3> in, int offset, int count, int factor)
{
    const int ny = factor * y_.n;
    const int nz = factor * z_.n;
    const auto& fy = factor == 2 ? y_.atom : y_.node;
    const auto& fz = factor == 2 ? z_.atom : z_.node;
    for (int x = 0; x < count; ++x)
    {
        for (int j = 0; j < ny; ++j)
        {
            for (int q = 0; q < z_.n; ++q)
            {
                Vec3 sum{};
                for (int k = 0; k < nz; ++k)
                    sum = sum + in[(x * ny + j) * nz + k] * fz[q * nz + k];
                work_[j * z_.n + q] = sum;
            }
        }
        for (int p = 0; p < y_.n; ++p)
        {
            for (int q = 0; q < z_.n; ++q)
            {
                Vec3 sum{};
                for (int j = 0; j < ny; ++j)
                    sum = sum + work_[j * z_.n + q] * fy[p * ny + j];
                field_[26 * (p * z_.n + q) + offset + x] = sum;
            }
        }
    }
}

void ModalProjection::scatter(std::span<Vec3> out, int offset, int count, int factor)
{
    const int ny = factor * y_.n;
    const int nz = factor * z_.n;
    const auto& fy = factor == 2 ? y_.atom : y_.node;
    const auto& fz = factor == 2 ? z_.atom : z_.node;
    for (int x = 0; x < count; ++x)
    {
        for (int j = 0; j < ny; ++j)
        {
            for (int q = 0; q < z_.n; ++q)
            {
                Vec3 sum{};
                for (int p = 0; p < y_.n; ++p)
                    sum = sum + impulse_[26 * (p * z_.n + q) + offset + x] * fy[p * ny + j];
                work_[j * z_.n + q] = sum;
            }
        }
        for (int j = 0; j < ny; ++j)
        {
            for (int k = 0; k < nz; ++k)
            {
                Vec3 sum{};
                for (int q = 0; q < z_.n; ++q)
                    sum = sum + work_[j * z_.n + q] * fz[q * nz + k];
                out[(x * ny + j) * nz + k] = sum;
            }
        }
    }
}

void ModalProjection::project(std::span<Vec3> atoms, std::span<Vec3> nodes, std::span<Vec3> atom_impulse,
                              std::span<Vec3> node_impulse)
{
    check_fields(atoms, nodes);
    if (atom_impulse.size() != atoms.size() || node_impulse.size() != nodes.size())
        throw std::invalid_argument("ModalProjection: invalid impulse sizes");
    transform(atoms, 0, 17, 2);
    transform(nodes, 17, 9, 1);
    if (!std::ranges::all_of(field_, finite))
        throw std::overflow_error("ModalProjection: nonfinite transformed field");
    for (int j = 0; j < modes_; ++j)
    {
        const auto f = std::span(field_).subspan(std::size_t{26} * j, 26);
        const auto r = std::span(impulse_).subspan(std::size_t{26} * j, 26);
        blocks_[index_[j]].project(f.first(17), f.last(9), r.first(17), r.last(9));
    }
    const auto ra = std::span(physical_).first(atoms.size());
    const auto rn = std::span(physical_).last(nodes.size());
    scatter(ra, 0, 17, 2);
    scatter(rn, 17, 9, 1);

    // M^{-1} times the physical impulse is a correction in range(U).
    // Adding it to the original field retains all of ker(P^T).
    const auto update = [](auto z, auto r, auto out, const auto& mass, int area, bool publish) {
        for (int i = 0; i < static_cast<int>(mass.size()); ++i)
        {
            for (int j = i * area; j < (i + 1) * area; ++j)
            {
                const Vec3 next = z[j] + r[j] / mass[i];
                if (publish)
                {
                    out[j] = r[j];
                    z[j] = next;
                }
                else if (!finite(r[j]) || !finite(next))
                {
                    throw std::overflow_error("ModalProjection: nonfinite projection");
                }
            }
        }
    };
    for (bool publish : {false, true})
    {
        update(atoms, ra, atom_impulse, weights_.atom_mass, 4 * modes_, publish);
        update(nodes, rn, node_impulse, weights_.node_mass, modes_, publish);
    }
}

void ModalProjection::residual(std::span<const Vec3> atoms, std::span<const Vec3> nodes, std::span<Vec3> result) const
{
    check_fields(atoms, nodes);
    if (result.size() != nodes.size())
        throw std::invalid_argument("ModalProjection: invalid residual size");
    const auto staged = std::span(physical_).first(result.size());
    // H^T D (a - H f), directly in physical coordinates. Each of the
    // two transverse factors is [1/2,1,1/2] for P^T or [1/4,3/2,1/4]
    // for P^T P. Opposite periodic neighbours can coincide.
    for (int j = 0; j < modes_; ++j)
    {
        const auto& t = stencil_[j];
        std::array<Vec3, 9> g;
        for (int i = 0; i < 9; ++i)
        {
            Vec3 v{};
            for (int p = 0; p < 9; ++p)
                v = v + nodes[i * modes_ + t.nodes[p]] * (p == 4 ? 2.25 : p % 2 ? .375 : .0625);
            g[i] = v;
        }
        for (int x = 0; x < 17; x += 2)
        {
            const int l = x / 2;
            Vec3 v{};
            for (int p = 0; p < 9; ++p)
                v = v + atoms[4 * x * modes_ + t.atoms[p]] * (p == 4 ? 1. : p % 2 ? .5 : .25);
            staged[l * modes_ + j] = (v - g[l]) * weights_.test_weight[x];
        }
        for (int x = 1; x < 17; x += 2)
        {
            const int i = x / 2;
            Vec3 v{};
            for (int p = 0; p < 9; ++p)
                v = v + atoms[4 * x * modes_ + t.atoms[p]] * (p == 4 ? 1. : p % 2 ? .5 : .25);
            const Vec3 w = (v - (g[i] + g[i + 1]) * .5) * (.5 * weights_.test_weight[x]);
            for (int k : {i, i + 1})
                staged[k * modes_ + j] = staged[k * modes_ + j] + w;
        }
    }
    if (!std::ranges::all_of(staged, finite))
        throw std::overflow_error("ModalProjection: nonfinite residual");
    std::ranges::copy(staged, result.begin());
}

} // namespace ATV::cpu::multiscale::internal
