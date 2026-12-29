#pragma once
#include "atomiverse/core/scf/rt_td.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include <vector>

namespace ATV::cpu::scf::internal
{
class ExactJK;
using RTMatrix = xt::xtensor<std::complex<double>, 2, xt::layout_type::column_major>;

/// Occupied columns in a canonical basis. A restricted channel has weight two.
struct RTOrbitals
{
    RTOrbitals(const RealMatrix& c, int occupied, double weight);
    void action(const RTMatrix& generator, double time, RTMatrix& state);
    void density(const RTMatrix& state);
    double weight_;
    RTMatrix q, p, h;
    std::array<RTMatrix, 3> position;
    RTMatrix c_, ao_, f_, work_, half_, term_, next_, d_, square_;
};

/// One integral expansion shared by the occupied channels of a trajectory.
struct RTPropagator
{
    RTPropagator(const SlaterDeterminant& det, const xt::xtensor<double, 2>& core, const xt::xtensor<double, 4>& eri,
                 const ExactJK* cache = nullptr);
    ~RTPropagator() = default;
    RTPropagator(const RTPropagator&) = delete;
    RTPropagator& operator=(const RTPropagator&) = delete;
    static void require_memory(double n, const ATV::scf::internal::RTSnapshots& snapshots, double eri_bytes,
                               const ExactJK* cache, double budget_mb, bool unrestricted, bool frozen);
    void fock();
    void midpoint(double dt);
    void sample(ATV::scf::RTSample& out, const xt::xtensor<double, 2>& overlap, const std::array<double, 3>& nuclear);
    std::vector<RTOrbitals> channels;

    const xt::xtensor<double, 2>& core_;
    xt::xtensor<double, 3> pair_rows_;
    std::vector<const double*> rows_;

  private:
    template <std::size_t Spins>
    void contract_();
};
} // namespace ATV::cpu::scf::internal
