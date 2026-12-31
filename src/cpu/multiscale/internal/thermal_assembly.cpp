/// @file cpu/multiscale/internal/thermal_assembly.cpp
/// @brief Row sums of the capacity matrix and the scalar conduction form.
#include "atomiverse/cpu/multiscale/internal/thermal_assembly.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

#include "atomiverse/cpu/finite_element/element.h"
#include "atomiverse/cpu/finite_element/internal/hex8_mass.h"
#include "atomiverse/cpu/finite_element/weak_form.h"

#include "oriented_brick.h"

namespace ATV::cpu::multiscale::internal
{

ThermalAssembly thermal_assembly(std::span<const Vec3> nodes, std::span<const std::array<int, 8>> cells,
                                 double volumetric_capacity, double conductivity)
{
    const auto n = nodes.size();
    if (n < 8 || cells.empty() || n > std::vector<double>{}.max_size() / n)
        throw std::invalid_argument("expected a nonempty Hex8 mesh for dense thermal assembly");
    if (!(volumetric_capacity > 0) || !std::isfinite(volumetric_capacity))
        throw std::invalid_argument("expected a positive finite volumetric heat capacity");
    const fem::Conduction law(conductivity);

    // Reject unused rows before allocating the dense matrix. Sort only the duplicate keys.
    std::vector<bool> used(n);
    std::set<std::array<int, 8>> seen;
    for (auto key : cells)
    {
        std::ranges::sort(key);
        if (key.front() < 0 || static_cast<std::size_t>(key.back()) >= n ||
            std::ranges::adjacent_find(key) != key.end())
            throw std::invalid_argument("expected eight distinct valid node indices per brick");
        if (!seen.insert(key).second)
            throw std::invalid_argument("duplicate thermal brick");
        for (int row : key)
            used[row] = true;
    }
    if (std::ranges::find(used, false) != used.end())
        throw std::invalid_argument("a thermal node belongs to no brick");

    const fem::LinearHexahedron hex;
    ThermalAssembly result{std::vector<double>(n), std::vector<double>(n * n)};
    for (const auto& cell : cells)
    {
        std::array<Vec3, 8> position{};
        std::array<std::array<double, 3>, 8> coordinates{};
        for (int a = 0; a < 8; ++a)
        {
            position[a] = nodes[cell[a]] - nodes[cell[0]];
            for (int d = 0; d < 3; ++d)
                coordinates[a][d] = position[a][d];
        }
        const auto volumes = fem::internal::hex8_nodal_volumes(coordinates);
        std::array<double, 64> local{};
        if (!volumes || !oriented_brick(position) ||
            !fem::integrate(hex, position, [&](std::span<const Vec3> gradient, double volume) {
                // A rounded quadrature weight can bias the entire matrix even when
                // the final entries and the row sums look well resolved.
                if (!std::isnormal(volume) || !std::isnormal(volume * conductivity))
                    throw std::invalid_argument("unresolved thermal quadrature weight");
                law.add(gradient, volume, local);
            }))
            throw std::invalid_argument("invalid thermal brick geometry");

        for (int a = 0; a < 8; ++a)
        {
            const double part = volumetric_capacity * (*volumes)[a];
            auto& capacity = result.capacities[cell[a]];
            capacity += part;
            if (!std::isnormal((*volumes)[a]) || !std::isnormal(part) || !std::isfinite(capacity))
                throw std::invalid_argument("unrepresentable nodal heat capacity");

            // Even a positive diagonal can survive rounding away the off-diagonal fluxes.
            long double sum = 0;
            long double scale = 0;
            for (int b = 0; b < 8; ++b)
            {
                const double value = local[8 * a + b];
                auto& entry = result.stiffness[cell[a] * n + cell[b]];
                entry += value;
                if (!std::isfinite(entry))
                    throw std::invalid_argument("unrepresentable conduction matrix entry");
                sum += value;
                scale += std::abs(value);
            }
            if (!(local[8 * a + a] >= std::numeric_limits<double>::min()) ||
                std::abs(sum) > 256 * std::numeric_limits<double>::epsilon() * scale)
                throw std::invalid_argument("unresolved conduction matrix row");
        }
    }
    return result;
}

} // namespace ATV::cpu::multiscale::internal
