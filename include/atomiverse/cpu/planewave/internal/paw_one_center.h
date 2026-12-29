#pragma once
#include "atomiverse/core/real_harmonics.h"
#include "atomiverse/cpu/planewave/internal/paw_data.h"
#include <array>

namespace ATV::cpu::pw::internal
{
// Both beta projectors and Gaunt products use lm = l² + component,
// with components 0, cos(1), sin(1), ... including the Condon–Shortley phase.
class PawHarmonics
{
  public:
    explicit PawHarmonics(int limit);
    [[nodiscard]] const RealHarmonic& operator[](int lm) const { return polynomials_[lm]; }
    [[nodiscard]] double operator()(int lm, double x, double y, double z) const;

  private:
    std::vector<RealHarmonic> polynomials_;
};

struct PawChannel
{
    int i, j, l;
    const std::vector<double>* charge;
    struct Product
    {
        int pair, lm;
        double gaunt;
    };
    std::vector<Product> products;
};

// One immutable pair map and angular quadrature per species, with reusable
// radial scratch. Evaluate atoms of the same species sequentially.
class PawOneCenter
{
  public:
    explicit PawOneCenter(const NcPotentialData& data);
    [[nodiscard]] const auto& channels() const { return channels_; }
    [[nodiscard]] const auto& shells() const { return shells_; }
    [[nodiscard]] const PawHarmonics& harmonics() const { return harmonics_; }
    [[nodiscard]] int size() const { return static_cast<int>(shells_.size()); }
    std::array<double, 4> evaluate(std::span<const double> packed, std::span<double> delta, bool rounded);

  private:
    const NcPotentialData& data_;
    std::vector<int> shells_;
    PawHarmonics harmonics_;
    std::vector<PawChannel> channels_;
    int nr_, nm_, na_ = 0;
    std::vector<double> y_, dt_, dp_, weights_, u_, v_, source_, radial_, rho_, energy_, potential_;
    std::array<std::vector<double>, 3> gradient_, flux_;
    void angular_grid(int limit);
    void apply_pairs(std::span<const double> packed, std::span<double> delta, int ps, bool transpose);
    double hartree();
    double xc(bool rounded, const std::vector<double>& core);
};
} // namespace ATV::cpu::pw::internal
