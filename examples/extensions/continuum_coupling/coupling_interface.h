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

// One sparse row per interface site. The same scalar weights act on x,y,z.
class Interface {
  public:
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

    // H maps nodal positions or displacements to material sites.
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

    // H transpose maps work-conjugate forces back to the continuum.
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
