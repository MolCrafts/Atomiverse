/// @file src/cpu/semiempirical/dftb2_gbsa.h
/// @brief Geometry-dependent reaction matrix for the molecular charge loop.
#pragma once

#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "dftb2_surface.h"
#include <numeric>

namespace ATV::cpu::semiempirical::internal::dftb2
{
class ReactionField
{
  public:
    using Forces = std::array<std::vector<AccReal>, 3>;

    void reserve(std::size_t n);
    /// @param molecule Full list of the owned atoms, in which each partner appears once.
    void prepare(const Frame& frame, const GBSA& solvent, const PairList* molecule);
    [[nodiscard]] double potential(std::span<const double> dq, int a) const
    {
        const auto* row = matrix_.data() + static_cast<std::size_t>(a) * radius_.size();
        return std::inner_product(row, row + radius_.size(), dq.begin(), 0.);
    }
    [[nodiscard]] double energy(std::span<const double> dq) const;
    [[nodiscard]] double surface() const { return surface_; }
    void add_gradient(const Frame& frame, const std::vector<double>& dq, Forces* force, std::array<double, 6>* stress);

  private:
    void assemble(const Frame& frame, const GBSA& solvent);
    double smooth_surface(int i, const GBSA& solvent);
    std::vector<int> nearby_;
    std::vector<std::pair<int, Vec3>> derivatives_;
    std::vector<double> matrix_, radius_, born_, chain_, partial_;
    std::vector<int> partners_;
    std::vector<Vec3> forces_;
    std::vector<Vec3> positions_;
    AccessibleSurface cavity_;
    [[nodiscard]] std::span<const int> partners(int i) const
    {
        const auto stride = radius_.size() - 1;
        return std::span{partners_}.subspan(i * stride, stride);
    }
    double surface_ = 0., factor_ = 0.;
};
} // namespace ATV::cpu::semiempirical::internal::dftb2
