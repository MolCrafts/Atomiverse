#include "atomiverse/cpu/finite_element/assembly.h"

#include "atomiverse/cpu/finite_element/internal/enhanced_strain.h"
#include "atomiverse/cpu/finite_element/internal/hex8_mass.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV::cpu::fem
{

namespace
{

[[noreturn]] void reject_shape(int element)
{
    throw std::invalid_argument("finite elements: element " + std::to_string(element) +
                                " is flat or inverted; order its nodes so that its volume is "
                                "positive");
}

// Average nodal pressure (Bonet and Burton, 1998). For the tetrahedra
// meeting at p, W = Σ V/4 and q·u = Σ (V/4) div u. Each vertex contributes
// B (q·u)² / (2 W) to the energy, hence one rank-one update to K.
struct NodalVolume
{
    double weight = 0;
    std::map<int, Vec3> gradient;
};

template <typename AppendRow>
void add_bulk(std::span<NodalVolume> volumes, double bulk, std::vector<std::map<int, double>>& rows,
              const AppendRow& append)
{
    // Store the nonzeros of Q and its transpose in vertex order so each
    // row of Qᵀ diag(B/W) Q can be accumulated independently, in that order.
    using Entries = std::vector<std::pair<int, double>>;
    const int nodes = static_cast<int>(volumes.size());
    std::vector<Entries> q(nodes);
    std::vector<Entries> incident(rows.size());
    std::vector<double> scale(nodes);
    for (int p = 0; p < nodes; ++p)
    {
        auto& [weight, gradient] = volumes[p];
        scale[p] = bulk / weight;
        for (const auto& [node, g] : gradient)
        {
            for (int i = 0; i < 3; ++i)
            {
                if (g[i] == 0)
                    continue;
                const int row = 3 * node + i;
                q[p].emplace_back(row, g[i]);
                incident[row].emplace_back(p, g[i]);
            }
        }
        gradient.clear();
    }

    // A row stamp avoids clearing the entire workspace for each row.
    // Each product costs O(1), then sort only the distinct columns touched.
    std::vector<int> stamp(rows.size(), -1);
    std::vector<int> columns;
    std::vector<double> sum(rows.size());
    for (int row = 0; row < static_cast<int>(rows.size()); ++row)
    {
        columns.clear();
        const auto add = [&](int column, double value) {
            if (stamp[column] != row)
            {
                stamp[column] = row;
                columns.push_back(column);
                sum[column] = value;
                return;
            }
            sum[column] += value;
        };
        for (const auto& [column, value] : rows[row])
            add(column, value);
        rows[row].clear();
        for (const auto& [p, g] : incident[row])
        {
            for (const auto& [column, h] : q[p])
            {
                // Scale the higher index first in both triangles for exact symmetry.
                add(column, row >= column ? scale[p] * g * h : scale[p] * h * g);
            }
        }
        std::ranges::sort(columns);
        append(columns, sum);
    }
}

} // namespace

void for_each_element(const Frame& frame, const Element& element,
                      const std::function<void(int, std::span<const int>, std::span<const Vec3>)>& visit)
{
    const int nodes = frame.block("nodes").rows();
    const auto x = frame.span(kNodePosition[0]);
    const auto y = frame.span(kNodePosition[1]);
    const auto z = frame.span(kNodePosition[2]);
    const auto element_nodes = frame.span(kElementNodes);
    const int size = static_cast<int>(element.nodes().size());
    if (element_nodes.cols() != size)
    {
        throw std::invalid_argument("finite elements: the mesh has " + std::to_string(element_nodes.cols()) +
                                    " nodes per element, but the element has " + std::to_string(size));
    }
    std::vector<int> rows(size);
    std::vector<Vec3> position(size);
    for (int e = 0; e < frame.block("elements").rows(); ++e)
    {
        for (int a = 0; a < size; ++a)
        {
            const int n = element_nodes(e, a);
            if (n < 0 || n >= nodes)
            {
                throw std::invalid_argument("finite elements: element " + std::to_string(e) + " names node " +
                                            std::to_string(n) + ", but the mesh has " + std::to_string(nodes) +
                                            " nodes");
            }
            rows[a] = n;
            position[a] = {x[n], y[n], z[n]};
        }
        visit(e, rows, position);
    }
}

SparseMatrix stiffness(const Frame& frame, const Element& element, const WeakForm& weak_form)
{
    const auto* hex = dynamic_cast<const LinearHexahedron*>(&element);
    const bool enhanced = hex != nullptr && hex->strain() == HexahedronStrain::Enhanced;
    const auto* material = dynamic_cast<const Elasticity*>(&weak_form);
    if (enhanced && material == nullptr)
        throw std::invalid_argument("LinearHexahedron: enhanced strain requires Elasticity");
    const bool nodal = material != nullptr && material->volumetric_strain() == VolumetricStrain::Nodal;
    if (nodal && !dynamic_cast<const LinearTetrahedron*>(&element))
        throw std::invalid_argument("Elasticity: use LinearTetrahedron for Nodal volumetric strain or select Element");
    const int width = static_cast<int>(weak_form.unknowns().size());
    const int nodes = frame.block("nodes").rows();
    const int size = static_cast<int>(element.nodes().size()) * width;
    std::vector<std::map<int, double>> rows(static_cast<std::size_t>(nodes) * width);
    std::vector<double> matrix(static_cast<std::size_t>(size) * size);
    std::vector<bool> used(nodes, false);
    std::vector<NodalVolume> volumes(nodal ? nodes : 0);
    for_each_element(frame, element, [&](int e, std::span<const int> node, std::span<const Vec3> position) {
        if (enhanced)
        {
            if (!internal::enhanced_stiffness(*hex, *material, position, matrix, e))
                reject_shape(e);
        }
        else
        {
            matrix.assign(matrix.size(), 0.0);
            if (!integrate(element, position, [&](std::span<const Vec3> gradient, double volume) {
                    weak_form.add(gradient, volume, matrix);
                    if (!nodal)
                        return;
                    const double share = volume / 4;
                    for (const int p : node)
                    {
                        auto& vertex = volumes[p];
                        vertex.weight += share;
                        for (std::size_t a = 0; a < node.size(); ++a)
                        {
                            Vec3& g = vertex.gradient[node[a]];
                            g = g + gradient[a] * share;
                        }
                    }
                }))
                reject_shape(e);
        }
        const auto global = [&](int local) { return node[local / width] * width + local % width; };
        for (int r = 0; r < size; ++r)
        {
            for (int c = 0; c < size; ++c)
                rows[global(r)][global(c)] += matrix[r * size + c];
        }
        for (const int n : node)
            used[n] = true;
    });
    for (int n = 0; n < nodes; ++n)
    {
        if (!used[n])
            throw std::invalid_argument("finite elements: node " + std::to_string(n) + " belongs to no element");
    }
    if (!nodal)
        return SparseMatrix(rows);

    SparseMatrix result({});
    add_bulk(volumes, material->bulk_modulus(), rows, [&](std::span<const int> columns, std::span<const double> sum) {
        for (const int column : columns)
        {
            result.column_.push_back(column);
            result.value_.push_back(sum[column]);
        }
        result.start_.push_back(static_cast<int>(result.column_.size()));
    });
    return result;
}

std::vector<double> lumped_mass(const Frame& frame, const Element& element, double density)
{
    if (!(density > 0) || !std::isfinite(density))
        throw std::invalid_argument("finite elements: the density must be positive");
    std::vector<double> mass(frame.block("nodes").rows(), 0.0);
    if (dynamic_cast<const LinearHexahedron*>(&element))
    {
        for_each_element(frame, element, [&](int e, std::span<const int> node, std::span<const Vec3> position) {
            std::array<std::array<double, 3>, 8> coordinates{};
            for (int a = 0; a < 8; ++a)
            {
                for (int d = 0; d < 3; ++d)
                    coordinates[a][d] = position[a][d];
            }
            const auto volume = internal::hex8_nodal_volumes(coordinates);
            if (!volume)
                reject_shape(e);
            for (int a = 0; a < 8; ++a)
            {
                const double part = density * (*volume)[a];
                mass[node[a]] += part;
                if (!(part > 0) || !std::isfinite(mass[node[a]]))
                {
                    throw std::invalid_argument("finite elements: unrepresentable brick mass at element " +
                                                std::to_string(e));
                }
            }
        });
        return mass;
    }

    const std::size_t size = element.nodes().size();
    // ∫ N² on the reference element; its map is taken as uniform here.
    std::vector<double> value(size);
    std::vector<double> share(size, 0.0);
    double total = 0;
    for (const auto& [at, weight] : element.points())
    {
        element.values(at, value);
        for (std::size_t a = 0; a < size; ++a)
        {
            share[a] += weight * value[a] * value[a];
            total += weight * value[a] * value[a];
        }
    }
    for_each_element(frame, element, [&](int e, std::span<const int> node, std::span<const Vec3> position) {
        double volume = 0;
        if (!integrate(element, position, [&](std::span<const Vec3>, double part) { volume += part; }))
            reject_shape(e);
        for (std::size_t a = 0; a < size; ++a)
            mass[node[a]] += density * volume * share[a] / total;
    });
    return mass;
}

} // namespace ATV::cpu::fem
