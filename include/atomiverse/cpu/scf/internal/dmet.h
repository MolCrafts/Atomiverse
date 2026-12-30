/// @file cpu/scf/internal/dmet.h
/// @brief Schmidt decomposition and interacting-bath energy contractions.
#pragma once

#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/dmet.h"

#include <span>

namespace ATV::cpu::scf::internal
{
class ExactJK;
struct IntegralView;

struct SchmidtSpace
{
    xt::xtensor<double, 2> columns; // Core, fragment, bath in the orthonormal basis.
    int core{};
    int active{};
};

SchmidtSpace schmidt_space(const RealMatrix& occupied, std::span<const int> fragment);

struct Impurity
{
    xt::xtensor<double, 2> bare, effective;
    xt::xtensor<double, 4> eri;

    /// First-index electronic share [Ha] for spin-summed RDMs.
    [[nodiscard]] double share(int fragment_size, const xt::xtensor<double, 2>& one,
                               const xt::xtensor<double, 4>& two) const;
};

Impurity hubbard_impurity(const SchmidtSpace& space, const xt::xtensor<double, 2>& hopping, double u);

DMETResult molecular_dmet(Frame& frame, const IntegralView& ints, const RealMatrix& lowdin, const RealMatrix& occupied,
                          const ExactJK* cache);
} // namespace ATV::cpu::scf::internal
