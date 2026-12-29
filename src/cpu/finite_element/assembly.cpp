#include "atomiverse/cpu/finite_element/assembly.h"

#include "atomiverse/cpu/finite_element/internal/enhanced_strain.h"

#include <cmath>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>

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
    const Elasticity* elasticity = nullptr;
    if (hex && hex->strain() == HexahedronStrain::Enhanced)
    {
        elasticity = dynamic_cast<const Elasticity*>(&weak_form);
        if (!elasticity)
            throw std::invalid_argument("LinearHexahedron: enhanced strain requires Elasticity");
    }
    const int width = static_cast<int>(weak_form.unknowns().size());
    const int nodes = frame.block("nodes").rows();
    const int size = static_cast<int>(element.nodes().size()) * width;
    std::vector<std::map<int, double>> rows(static_cast<std::size_t>(nodes) * width);
    std::vector<double> matrix(static_cast<std::size_t>(size) * size);
    std::vector<bool> used(nodes, false);
    for_each_element(frame, element, [&](int e, std::span<const int> node, std::span<const Vec3> position) {
        if (elasticity)
        {
            if (!internal::enhanced_stiffness(*hex, *elasticity, position, matrix, e))
                reject_shape(e);
        }
        else
        {
            matrix.assign(matrix.size(), 0.0);
            if (!integrate(element, position, [&](std::span<const Vec3> gradient, double volume) {
                    weak_form.add(gradient, volume, matrix);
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
