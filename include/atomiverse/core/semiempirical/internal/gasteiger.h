#pragma once
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::semiempirical::internal {
struct GasRow {
    char name[5];
    double a, b, c, divisor, seed;
};

// Gasteiger–Marsili parameters from AmberTools 26.0 GASPARM.DAT.
// Keep the lookup and the immutable device data in the same order.
struct GasTable {
    GasRow rows[37];
};
inline constexpr GasTable gas = {{
    {"h", 7.17, 6.24, -0.56, 20.02, 0.00},
    {"c1", 10.39, 9.45, 0.73, 20.57, 0.00},
    {"c2", 8.79, 9.32, 1.51, 19.62, 0.00},
    {"c3", 7.98, 9.18, 1.88, 19.04, 0.00},
    {"cg", 8.79, 9.32, 1.51, 19.62, 0.04},
    {"n1", 15.68, 11.70, -0.27, 27.11, 0.00},
    {"n2", 12.87, 11.15, 0.85, 24.87, 0.00},
    {"n3", 11.54, 10.82, 1.36, 23.72, 0.00},
    {"na", 12.32, 11.20, 1.34, 24.86, 0.00},
    {"na+", 12.32, 11.20, 1.34, 24.86, 1.00},
    {"ng", 12.32, 11.20, 1.34, 24.86, 0.32},
    {"n4", 0.00, 11.86, 11.86, 23.72, 1.00},
    {"o2", 17.07, 13.79, 0.47, 31.33, 0.00},
    {"o3", 14.18, 12.92, 1.39, 28.49, 0.00},
    {"o-1", 17.07, 13.79, 0.47, 31.33, -1.00},
    {"o-2", 17.07, 13.79, 0.47, 31.33, -0.50},
    {"os", 17.07, 13.79, 0.47, 31.33, -1.00},
    {"op#", 17.07, 13.79, 0.47, 31.33, -1.00},
    {"op", 17.07, 13.79, 0.47, 31.33, -0.50},
    {"op=", 17.07, 13.79, 0.47, 31.33, -0.67},
    {"s", 10.14, 9.13, 1.38, 20.65, 0.00},
    {"s2", 10.88, 9.485, 1.325, 21.69, 0.00},
    {"s-1", 10.88, 9.485, 1.325, 21.69, -1.00},
    {"s3", 10.14, 9.13, 1.38, 20.65, 0.00},
    {"so", 10.14, 9.13, 1.38, 20.65, 1.00},
    {"so1", 12.00, 10.805, 1.195, 24.00, 1.00},
    {"so2", 12.00, 10.805, 1.195, 24.00, 2.00},
    {"so3", 12.00, 10.805, 1.195, 24.00, 3.00},
    {"so4", 12.00, 10.805, 1.195, 24.00, 4.00},
    {"f", 14.66, 13.85, 2.31, 30.82, 0.00},
    {"cl", 11.00, 9.69, 1.35, 22.04, 0.00},
    {"br", 10.08, 8.47, 1.16, 19.71, 0.00},
    {"i", 9.90, 7.96, 0.96, 18.82, 0.00},
    {"p#", 8.90, 8.24, 0.96, 18.10, 1.00},
    {"p=", 8.90, 8.24, 0.96, 18.10, 0.01},
    {"pn", 8.90, 8.24, 0.96, 18.10, 0.00},
    {"p", 8.90, 8.24, 0.96, 18.10, 0.00},
}};

inline int gas_type(const std::string& label) {
    const auto* row =
        std::find_if(std::begin(gas.rows), std::end(gas.rows),
                     [&](const GasRow& r) { return label == r.name; });
    if (row == std::end(gas.rows))
        throw std::invalid_argument("No GAS parameters for atom type " + label);
    return static_cast<int>(row - gas.rows);
}

// Stable scatter retains the input bond order within each gather row.
struct GasGraph {
    std::vector<unsigned char> types;
    std::vector<std::size_t> offsets, neighbors;

    GasGraph() = default;
    template <class Index>
    GasGraph(const std::vector<int>& ids, const std::vector<Index>& first,
             const std::vector<Index>& second) {
        const auto n = ids.size();
        if (!n || first.empty() || first.size() != second.size())
            throw std::invalid_argument(
                "Gasteiger requires atoms and explicit bonds");
        for (int id : ids) {
            if (static_cast<std::size_t>(id) >= std::size(gas.rows))
                throw std::invalid_argument("Invalid GAS type_id");
            types.push_back(static_cast<unsigned char>(id));
        }
        offsets.resize(n + 1);
        neighbors.resize(2 * first.size());
        for (std::size_t k = 0; k < first.size(); ++k) {
            if (static_cast<std::size_t>(first[k]) >= n
                || static_cast<std::size_t>(second[k]) >= n
                || first[k] == second[k])
                throw std::invalid_argument("Invalid GAS bond endpoint");
            ++offsets[first[k] + 1];
            ++offsets[second[k] + 1];
        }
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        auto cursor = offsets;
        for (std::size_t k = 0; k < first.size(); ++k) {
            neighbors[cursor[first[k]]++] = second[k];
            neighbors[cursor[second[k]]++] = first[k];
        }

        // A single RMS stopping criterion is valid only for one molecule.
        // Reuse the scatter cursor to mark neighbors seen in each row.
        std::fill(cursor.begin(), cursor.end(), n);
        std::vector<std::size_t> queue{0};
        std::vector<bool> visited(n);
        visited[0] = true;
        for (std::size_t k = 0; k < queue.size(); ++k) {
            const auto i = queue[k];
            for (auto edge = offsets[i]; edge < offsets[i + 1]; ++edge) {
                const auto j = neighbors[edge];
                if (cursor[j] == i)
                    throw std::invalid_argument("Duplicate GAS bond");
                cursor[j] = i;
                if (!visited[j]) {
                    visited[j] = true;
                    queue.push_back(j);
                }
            }
        }
        if (queue.size() != n)
            throw std::invalid_argument(
                "Gasteiger requires one connected graph");
    }
};
} // namespace ATV::semiempirical::internal
