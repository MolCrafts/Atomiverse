#include "atomiverse/cpu/potentials/dihedral_table_cut.h"
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
DihedralTableCut::DihedralTableCut(Samples angles, const Samples& energies, const Samples& torques, int points,
                                   std::vector<double> K, std::vector<double> theta_lo, std::vector<double> theta_hi,
                                   bool spline)
    : DihedralTable(std::move(angles), energies, torques, points, spline), k_(std::move(K)), lo_(std::move(theta_lo)),
      hi_(std::move(theta_hi))
{
    const auto count = energies.size();
    if (k_.size() != count || lo_.size() != count || hi_.size() != count)
        throw std::invalid_argument("DihedralTableCut: supply K, theta_lo and theta_hi for every table");
    taper_.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
    {
        if (spline && energies[i].size() < 3)
            throw std::invalid_argument("DihedralTableCut: supply at least three knots per spline");
        if (!std::isfinite(k_[i]) || !(0 <= lo_[i] && lo_[i] < hi_[i] && hi_[i] <= std::numbers::pi))
            throw std::invalid_argument("DihedralTableCut: require finite K and 0 <= theta_lo < theta_hi <= pi");
        const double inv = 1 / (hi_[i] - lo_[i]);
        if (!std::isfinite(inv * inv) || !std::isfinite(k_[i] * k_[i]) || !std::isfinite(2 * k_[i] * inv * inv))
            throw std::invalid_argument("DihedralTableCut: taper coefficient overflow");
        taper_.push_back({k_[i], lo_[i], std::cos(lo_[i]), inv});
    }
}
} // namespace ATV::cpu
