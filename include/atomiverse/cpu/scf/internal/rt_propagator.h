#pragma once
#include "atomiverse/core/scf/rt_td.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include <span>
#include <vector>

namespace ATV::cpu::scf::internal
{
class ExactJK;
using RTMatrix = xt::xtensor<std::complex<double>, 2, xt::layout_type::column_major>;
using RTPosition = std::array<xt::xtensor<double, 2>, 3>;

/// Occupied columns in a canonical basis. A restricted channel has weight two.
class RTOrbitals
{
  public:
    RTOrbitals(const RealMatrix& c, int occupied, double weight);
    void action(const RTMatrix& generator, double time, RTMatrix& state);

  private:
    friend class RTPropagator;
    void transform(const RTMatrix& ao);
    void density(const RTMatrix& state, RTMatrix& out);
    double weight_;
    RTMatrix q_, h_, c_, ao_, f_, work_, half_, term_, next_, d_, square_;
};

/// One integral expansion shared by the occupied channels of a trajectory.
class RTPropagator
{
  public:
    RTPropagator(const SlaterDeterminant& det, const xt::xtensor<double, 2>& core, const xt::xtensor<double, 4>& eri,
                 const ExactJK* cache = nullptr);
    ~RTPropagator() = default;
    RTPropagator(const RTPropagator&) = delete;
    RTPropagator& operator=(const RTPropagator&) = delete;
    static void require_memory(double n, const ATV::scf::internal::RTSnapshots& snapshots, double eri_bytes,
                               const ExactJK* cache, double budget_mb, bool unrestricted, bool frozen);
    void impulse(const RTPosition& position, const ATV::scf::internal::RTImpulse& field);
    void advance_frozen();
    void fock(std::span<const RTMatrix> densities);
    void midpoint(double dt);
    void sample(ATV::scf::RTSample& out, const xt::xtensor<double, 2>& overlap, const RTPosition& position,
                const std::array<double, 3>& nuclear);
    [[nodiscard]] const RTMatrix& density(std::size_t spin) const { return densities_.at(spin); }
    [[nodiscard]] const RTMatrix& hamiltonian(std::size_t spin) const { return channels_.at(spin).h_; }

  private:
    template <std::size_t Spins>
    void contract_(std::span<const RTMatrix> densities);

    const SlaterDeterminant& det_;
    const xt::xtensor<double, 2>& core_;
    std::vector<RTOrbitals> channels_;
    std::vector<RTMatrix> densities_;
    RealMatrix coulomb_density_;
    xt::xtensor<double, 3> pair_rows_;
    std::vector<const double*> rows_;
};
} // namespace ATV::cpu::scf::internal
