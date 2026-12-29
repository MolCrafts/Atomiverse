#pragma once

#include "atomiverse/cpu/scf/internal/ccsd_pack.h"
#include "atomiverse/cpu/scf/internal/spin_orbital_eri.h"
#include <array>
#include <vector>

namespace ATV::cpu::scf::internal
{
/// Setup-only products. In each Coulomb product at least one pair contains an occupied orbital.
class FittedIntegrals
{
  public:
    FittedIntegrals(const std::array<RealMatrix, 2>& factors, int na, int nb, int n);
    [[nodiscard]] SpinOrbital orbital(int p) const { return orbitals_[p]; }
    double operator()(int p, int q, int r, int s) const;

  private:
    std::vector<SpinOrbital> orbitals_;
    std::vector<int> pairs_;
    RealMatrix products_;
    int stride_;
};

/// Contractions in physical spin channels, with workspace owned by one amplitude cycle.
class DfUccsd
{
  public:
    using Tensor = xt::xtensor<double, 4>;
    DfUccsd(const std::array<RealMatrix, 2>& factors, const CCSDSolution& s);
    void ladders(const CCSDSolution& s, const Tensor& tau, Tensor& ladder);
    void rings(const CCSDSolution& s, const Tensor& interaction, const Tensor& right, Tensor& ring);

  private:
    static constexpr int tile = 12;
    struct Channel
    {
        int o, v, first_o, first_v;
        RealMatrix vv;
    };
    std::array<Channel, 2> spin_;
    std::array<std::array<xt::xtensor<double, 2>, 2>, 2> ovvv_;
    std::vector<double> input_, output_, occupied_, coulomb_, panel_, rows_;
    struct Pair
    {
        int i, a;
    };
    std::array<std::vector<Pair>, 3> transitions_;
    std::vector<double> x_, y_, w_, z_;
};
} // namespace ATV::cpu::scf::internal
