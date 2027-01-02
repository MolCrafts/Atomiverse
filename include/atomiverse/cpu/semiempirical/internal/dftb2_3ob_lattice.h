/// @file cpu/semiempirical/internal/dftb2_3ob_lattice.h
/// @brief Borrowed full image rows for one periodic SCC calculation.
#pragma once

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include <cmath>

namespace ATV::cpu::semiempirical::internal
{
class DftbImages
{
  public:
    DftbImages(const LaunchContext& ctx, double cutoff, double length_scale = 1.);

    // Candidate radius in Frame units for an inclusive physical cutoff.
    static double snapshot_reach(double cutoff, double extent = 0.);

    // A directed displacement in the requested length unit already includes the translation. Map only
    // the orbital and charge indices back to the owning atom, including B=A.
    template <class Visit>
    void for_each(int a, double cutoff_sq, Visit&& visit) const
    {
        const auto offset = list_->firstneigh[a];
        for (int j = 0; j < list_->numneigh[a]; ++j)
        {
            const int row = list_->neighbors[offset + j];
            const double dx = scale_ * (x_[row] - x_[a]);
            const double dy = scale_ * (y_[row] - y_[a]);
            const double dz = scale_ * (z_[row] - z_[a]);
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 <= cutoff_sq)
                visit(row < local_ ? row : owner_[row], dx, dy, dz, r2);
        }
    }

    // SK and repulsive tables use Bohr. Long-range screening generally needs
    // a wider list, so reject those rows before evaluating radial functions.
    template <class Visit>
    void bonds(int a, Visit&& visit) const
    {
        const double reach = bond_cutoff();
        constexpr double scale = units::kAngstromInBohr;
        for_each(a, reach * reach, [&](int b, double x, double y, double z, double r2) {
            visit(b, scale * x, scale * y, scale * z, scale * std::sqrt(r2));
        });
    }
    // Subtract the owned displacement in the same frame as the list so
    // wrapping a molecule across the cell cannot change its Bloch spectrum.
    [[nodiscard]] std::array<int, 3> translation(int a, int b, double x, double y, double z) const
    {
        const auto frac = box_.inv_cell() * Vec3{x + x_[a] - x_[b], y + y_[a] - y_[b], z + z_[a] - z_[b]};
        std::array<int, 3> image{};
        for (int d = 0; d < 3; ++d)
            image[d] = static_cast<int>(std::lround(frac[d]));
        return image;
    }

    // One orientation per pair, but both translations of self-images.
    template <class Visit>
    void translated_bonds(int a, Visit&& visit) const
    {
        const double reach = bond_cutoff();
        for_each(a, reach * reach, [&](int b, double x, double y, double z, double r2) {
            if (b < a)
                return;
            const auto image = translation(a, b, x, y, z);
            constexpr double scale = units::kAngstromInBohr;
            visit(b, scale * x, scale * y, scale * z, scale * std::sqrt(r2), image);
        });
    }
    static double bond_cutoff();
    [[nodiscard]] const Box& box() const { return box_; }

  private:
    const Box& box_;
    const PairList* list_;
    const int* owner_;
    int local_;
    double scale_;
    const StorageReal* x_;
    const StorageReal* y_;
    const StorageReal* z_;
};
} // namespace ATV::cpu::semiempirical::internal
