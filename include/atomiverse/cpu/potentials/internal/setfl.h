/// @file cpu/potentials/internal/setfl.h
/// @brief Uniform Hermite tables and the alloy prefix of a setfl stream.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <istream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/internal/read_finite.h"

namespace ATV::cpu::internal
{
struct SetflGrid
{
    int size;
    double inverse_step;

    struct Point
    {
        int index;
        double t;
        double inverse_step;
    };

    // Continue the first cubic below zero. Above the grid use both the
    // value and the slope at its last knot.
    [[nodiscard]] Point locate(double x) const
    {
        const double q = x * inverse_step;
        const int k = static_cast<int>(std::clamp(q, 0.0, static_cast<double>(size - 2)));
        return {k, std::min(q - k, 1.0), inverse_step};
    }
};

class SetflTable
{
  public:
    explicit SetflTable(std::istream& stream, int count)
    {
        std::vector<double> y;
        for (int i = 0; i < count; ++i)
        {
            double value{};
            if (!detail::read_finite(stream, value))
                throw std::invalid_argument("setfl: supply the declared number of finite samples per table");
            y.push_back(value);
        }
        if (std::ranges::all_of(y, [](double v) { return v == 0; }))
            return;
        auto slope = [&](int i) {
            if (i == 0)
                return y[1] - y[0];
            if (i == count - 1)
                return y[i] - y[i - 1];
            if (i == 1 || i == count - 2)
                return (y[i + 1] - y[i - 1]) * 0.5;
            return ((y[i - 2] - y[i + 2]) + 8 * (y[i + 1] - y[i - 1])) / 12;
        };
        intervals_.reserve(count - 1);
        double left = slope(0);
        for (int i = 0; i < count - 1; ++i)
        {
            const double right = slope(i + 1);
            const double dy = y[i + 1] - y[i];
            intervals_.push_back({y[i], left, 3 * dy - 2 * left - right, left + right - 2 * dy});
            left = right;
        }
    }

    struct Sample
    {
        double value, derivative;
    };

    [[nodiscard]] Sample sample(SetflGrid::Point point) const
    {
        if (intervals_.empty())
            return {};
        const auto [a, b, c, d] = intervals_[point.index];
        const double t = point.t;
        return {((d * t + c) * t + b) * t + a, ((3 * d * t + 2 * c) * t + b) * point.inverse_step};
    }

  private:
    struct Cubic
    {
        double a, b, c, d;
    };
    std::vector<Cubic> intervals_;
};

class Setfl
{
  public:
    using Triangle = std::vector<SetflTable>;

    // Consume exactly through r*phi. The caller owns any further triangles
    // and checks the end of its particular format.
    Setfl(std::istream& stream, const std::map<int, std::string>& mapping)
    {
        std::string line;
        for (int i = 0; i < 3; ++i)
        {
            if (!std::getline(stream, line))
                throw std::invalid_argument("setfl: expected three comment lines");
            if (auto pos = line.find("UNITS:"); pos != std::string::npos)
            {
                std::istringstream units(line.substr(pos + 6));
                std::string style;
                if (!(units >> style) || style != "metal")
                    throw std::invalid_argument("setfl: supply a file in metal units");
            }
        }
        read_labels(stream, mapping);
        double drho{};
        double dr{};
        if (!(stream >> rho_.size >> drho >> radius_.size >> dr >> cutoff_) || rho_.size < 2 || radius_.size < 2 ||
            !(drho > 0 && dr > 0 && cutoff_ > 0) || !std::isfinite(1 / drho) || !std::isfinite(1 / dr) ||
            !std::isfinite(cutoff_ * cutoff_))
            throw std::invalid_argument("setfl: supply two or more knots, positive grid spacings and cutoff");
        rho_.inverse_step = 1 / drho;
        radius_.inverse_step = 1 / dr;
        for (int a = 0; a < count_; ++a)
        {
            int number{};
            double mass{};
            double lattice{};
            std::string structure;
            if (!(stream >> number >> mass >> lattice >> structure) || !std::isfinite(mass) ||
                !std::isfinite(lattice) || mass <= 0)
                throw std::invalid_argument("setfl: expected atomic number, mass, lattice constant and structure");
            embedding_.emplace_back(stream, rho_.size);
            density_.emplace_back(stream, radius_.size);
        }
        pair_ = read_triangle(stream);
    }

    [[nodiscard]] Triangle read_triangle(std::istream& stream) const
    {
        Triangle table;
        for (int i = 0; i < count_ * (count_ + 1) / 2; ++i)
            table.emplace_back(stream, radius_.size);
        return table;
    }
    [[nodiscard]] static int pair_index(int a, int b)
    {
        const int hi = std::max(a, b);
        return hi * (hi + 1) / 2 + std::min(a, b);
    }
    [[nodiscard]] int element(int z) const { return z > 0 && z <= 118 ? index_[z] : -1; }
    [[nodiscard]] double cutoff() const { return cutoff_; }
    [[nodiscard]] SetflGrid::Point radius(double r) const { return radius_.locate(r); }
    [[nodiscard]] double max_radius() const { return (radius_.size - 1) / radius_.inverse_step; }
    [[nodiscard]] double max_density() const { return (rho_.size - 1) / rho_.inverse_step; }
    [[nodiscard]] SetflTable::Sample embedding(int a, double rho) const
    {
        return embedding_[a].sample(rho_.locate(rho));
    }
    [[nodiscard]] const SetflTable& density(int b) const { return density_[b]; }
    [[nodiscard]] const SetflTable& pair(int k) const { return pair_[k]; }

  private:
    void read_labels(std::istream& stream, const std::map<int, std::string>& mapping)
    {
        if (!(stream >> count_) || count_ < 1 || count_ > 118 || mapping.empty())
            throw std::invalid_argument("setfl: provide 1..118 elements and a nonempty mapping");
        std::map<std::string, int> labels;
        for (int i = 0; i < count_; ++i)
        {
            std::string name;
            if (!(stream >> name) || !labels.emplace(name, i).second)
                throw std::invalid_argument("setfl: provide distinct element labels");
        }
        index_.fill(-1);
        for (const auto& [z, label] : mapping)
        {
            const auto entry = labels.find(label);
            if (z <= 0 || z > 118 || entry == labels.end())
                throw std::invalid_argument("setfl: map atomic numbers 1..118 to distinct file labels");
            index_[z] = entry->second;
            labels.erase(entry);
        }
    }
    std::array<int, 119> index_{};
    int count_{};
    double cutoff_{};
    SetflGrid rho_{}, radius_{};
    std::vector<SetflTable> embedding_, density_;
    Triangle pair_;
};
} // namespace ATV::cpu::internal
