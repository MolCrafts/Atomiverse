/// @brief Canonical MP2 density contractions shared with analytic gradients.
#pragma once
#include "atomiverse/cpu/scf/internal/mp2_pack.h"

namespace ATV::cpu::scf::internal
{
/// One spin of the reference. Columns [0, nocc) of C are occupied.
struct SpinOrbitals
{
    SpinOrbitals(const SlaterDeterminant& det, SlaterDeterminant::Spin spin);
    [[nodiscard]] RealMatrix to_ao(const RealMatrix& X) const;
    RealMatrix C;
    RealVector eps;
    int nmo, nocc, nvir;
    RealMatrix Co, Cv;
};

struct CorrelationBlocks
{
    RealMatrix oo, vv;
};

CorrelationBlocks restricted_correlation(const xt::xtensor<double, 4>& t2,
                                         xt::xtensor<double, 4>* transition = nullptr);
CorrelationBlocks spin_correlation(const xt::xtensor<double, 4>& same, const xt::xtensor<double, 4>& opposite,
                                   SlaterDeterminant::Spin spin);
RealMatrix unrelaxed_density(const RealMatrix& doo, const RealMatrix& dvv, double factor);
MP2DensityResult mp2_density(const IntegralView& ints, const SlaterDeterminant& det, double energy, int order,
                             const ExactJK* cache = nullptr);
} // namespace ATV::cpu::scf::internal
