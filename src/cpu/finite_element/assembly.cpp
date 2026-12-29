#include "atomiverse/cpu/finite_element/assembly.h"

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

void add_bulk(std::span<const NodalVolume> volumes, double bulk, std::vector<std::map<int, double>>& rows)
{
    // Coalesce gradients before forming products. For s distinct neighbors
    // this takes O(s) scratch and O(s²) entries to scatter per vertex.
    std::vector<std::pair<int, double>> q;
    for (const auto& [weight, gradient] : volumes)
    {
        q.clear();
        const double scale = bulk / weight;
        for (const auto& [node, g] : gradient)
        {
            for (int i = 0; i < 3; ++i)
            {
                if (g[i] == 0)
                    continue;
                const int row = 3 * node + i;
                const double factor = scale * g[i];
                for (const auto& [column, value] : q)
                {
                    const double entry = factor * value;
                    rows[row][column] += entry;
                    rows[column][row] += entry;
                }
                rows[row][row] += factor * g[i];
                q.emplace_back(row, g[i]);
            }
        }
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
    const int width = static_cast<int>(weak_form.unknowns().size());
    const int nodes = frame.block("nodes").rows();
    const int size = static_cast<int>(element.nodes().size()) * width;
    std::vector<std::map<int, double>> rows(static_cast<std::size_t>(nodes) * width);
    std::vector<double> matrix(static_cast<std::size_t>(size) * size);
    std::vector<bool> used(nodes, false);
    const auto* material = dynamic_cast<const Elasticity*>(&weak_form);
    const bool nodal = material != nullptr && material->volumetric_strain() == VolumetricStrain::Nodal;
    if (nodal && !dynamic_cast<const LinearTetrahedron*>(&element))
        throw std::invalid_argument("Elasticity: use LinearTetrahedron for Nodal volumetric strain or select Element");
    std::vector<NodalVolume> volumes(nodal ? nodes : 0);
    for_each_element(frame, element, [&](int e, std::span<const int> node, std::span<const Vec3> position) {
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
    if (nodal)
        add_bulk(volumes, material->bulk_modulus(), rows);
    return SparseMatrix(rows);
}

std::vector<double> lumped_mass(const Frame& frame, const Element& element, double density)
{
    if (!(density > 0) || !std::isfinite(density))
        throw std::invalid_argument("finite elements: the density must be positive");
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
    std::vector<double> mass(frame.block("nodes").rows(), 0.0);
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
