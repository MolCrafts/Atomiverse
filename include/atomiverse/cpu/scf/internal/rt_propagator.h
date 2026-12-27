#pragma once
#include "atomiverse/core/scf/rt_td.h"
#include "atomiverse/cpu/scf/dense_matrix.h"
#include <vector>

namespace ATV::cpu::scf::internal {
class ExactJK;
using RTMatrix =
    xt::xtensor<std::complex<double>, 2, xt::layout_type::column_major>;

/// Per-run workspace. Q is in the canonical basis, P is spin-summed in AO.
class RTPropagator {
  public:
    RTPropagator(const RealMatrix& coefficients, int occupied,
                 const xt::xtensor<double, 2>& core,
                 const xt::xtensor<double, 4>& eri,
                 const ExactJK* cache = nullptr);
    RTPropagator(const RTPropagator&) = delete;
    static void require_memory(double n,
                               const ATV::scf::internal::RTSnapshots& snapshots,
                               double eri_bytes, const ExactJK* cache,
                               double budget_mb);
    void fock();
    void action(const RTMatrix& generator, double time, RTMatrix& state);
    void midpoint(double dt);
    void density(const RTMatrix& state);
    void sample(ATV::scf::RTSample& out, const xt::xtensor<double, 2>& overlap,
                const std::array<double, 3>& nuclear);
    RTMatrix q, p, h;
    std::array<RTMatrix, 3> position;

  private:
    const xt::xtensor<double, 2>& core_;
    xt::xtensor<double, 3> pair_rows_;
    std::vector<const double*> rows_;
    RTMatrix c_, ao_, f_, work_, half_, term_, next_, d_, square_;
};
} // namespace ATV::cpu::scf::internal
