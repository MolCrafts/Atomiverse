#pragma once

#include <array>
#include <cmath>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace coupling {
using Vector = std::array<double, 3>;
using Row = std::vector<std::pair<std::size_t, double>>;

/// @brief A sparse continuum-to-site map shared by all three coordinates.
class Interface {
  public:
    /// @param nodes Number of continuum boundary nodes.
    /// @param rows One list of node indices and dimensionless weights per site.
    Interface(std::size_t nodes, std::vector<Row> rows)
        : nodes_(nodes), rows_(std::move(rows)) {
        if (!nodes || rows_.empty())
            throw std::invalid_argument("empty interface");
        for (const auto& row : rows_) {
            double sum = 0.;
            for (auto [node, w] : row) {
                if (node >= nodes || !std::isfinite(w))
                    throw std::invalid_argument("bad interpolation entry");
                sum += w;
            }
            if (!std::isfinite(sum) || std::abs(sum - 1.) > 1.e-12)
                throw std::invalid_argument("weights must sum to one");
        }
    }

    /// @brief Apply the interpolation matrix H.
    /// @param nodes Nodal positions or displacements in the caller's length units.
    /// @return Site vectors in the same units and in input row order.
    std::vector<Vector> interpolate(std::span<const Vector> nodes) const {
        if (nodes.size() != nodes_)
            throw std::invalid_argument("wrong node count");
        std::vector<Vector> sites(rows_.size());
        for (std::size_t i = 0; i < rows_.size(); ++i)
            for (auto [j, w] : rows_[i])
                for (int k = 0; k < 3; ++k)
                    sites[i][k] += w * nodes[j][k];
        return sites;
    }

    /// @brief Apply the work-conjugate transpose of H.
    /// @param forces Site forces on the solid in the caller's force units.
    /// @return Nodal loads in the same units and in node index order.
    std::vector<Vector> reactions(std::span<const Vector> forces) const {
        if (forces.size() != rows_.size())
            throw std::invalid_argument("wrong site count");
        std::vector<Vector> nodes(nodes_);
        for (std::size_t i = 0; i < rows_.size(); ++i)
            for (auto [j, w] : rows_[i])
                for (int k = 0; k < 3; ++k)
                    nodes[j][k] += w * forces[i][k];
        return nodes;
    }

  private:
    std::size_t nodes_;
    std::vector<Row> rows_;
};
} // namespace coupling
