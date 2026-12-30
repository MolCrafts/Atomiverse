#pragma once
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/scf/internal/fixed_charge_dispersion.h"
#include <array>
#include <vector>

namespace ATV::cpu::semiempirical::internal
{
using Triple = std::array<double, 3>;
using Strain = std::array<double, 6>;

using scf::internal::add_dyad;
using Image = scf::internal::DispersionImage;

struct Wave
{
    Triple g;
    double w, w3, slope;
};

// Rows of the registered full list. The nonzero self images occur in
// opposite pairs. Keep both with half weight in symmetric contractions.
class Gfn2Lattice
{
  public:
    static constexpr double range = 50.;
    Gfn2Lattice(const Box& box, int atoms, double angstrom);
    void prepare(const Box& box);
    [[nodiscard]] std::span<const Image> dispersion_row(int i);
    void update(const LaunchContext& ctx);
    template <class F>
    void row(int i, double cutoff, F visit) const
    {
        const int start = list_->firstneigh[i];
        const int end = start + list_->numneigh[i];
        for (int p = start; p < end; ++p)
        {
            const int j = list_->neighbors[p];
            const int b = j < n_ ? j : owners_[j];
            if (b > i)
                continue;
            Triple r{};
            double r2 = 0;
            for (int d = 0; d < 3; ++d)
            {
                r[d] = (static_cast<double>(xyz_[d][i]) - xyz_[d][j]) * angstrom_ * units::kAngstromInBohr;
                r2 += r[d] * r[d];
            }
            if (r2 <= cutoff * cutoff)
                visit(Image{b, r, r2});
        }
    }
    [[nodiscard]] static double weight(int i, int j) { return i == j ? 0.5 : 1.; }
    [[nodiscard]] static Wave wave(Triple g, double alpha, double volume);
    [[nodiscard]] const auto& charge_translations() const { return charge_; }
    [[nodiscard]] const auto& moment_translations() const { return moments_; }
    [[nodiscard]] const auto& origins() const { return origins_; }
    [[nodiscard]] const auto& waves() const { return waves_; }
    [[nodiscard]] double alpha() const { return alpha_; }
    [[nodiscard]] double volume() const { return volume_; }

  private:
    void reciprocal(const Box& box, bool reserve);
    double angstrom_;
    std::vector<Image> short_row_;
    const PairList* list_ = nullptr;
    const int* owners_ = nullptr;
    int n_ = 0;
    std::array<const StorageReal*, 3> xyz_{};
    double volume_ = 0, alpha_ = 0;
    Mat3 cell_;
    std::vector<Wave> waves_;
    std::vector<Triple> charge_, moments_, origins_;
};
} // namespace ATV::cpu::semiempirical::internal
