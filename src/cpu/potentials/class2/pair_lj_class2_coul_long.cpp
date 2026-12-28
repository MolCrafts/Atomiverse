/// @brief Class2 9-6 pair with Ewald real-space Coulomb; the type table is
///        `potentials/class2/lj_class2_table.cpp`.

#include "atomiverse/cpu/potentials/class2/pair_lj_class2_coul_long.h"
#include "../internal/screened_lj_compute.h"
#include "atomiverse/potentials/class2/terms.h"
namespace ATV::cpu {
PairLJClass2CoulLong::PairLJClass2CoulLong(std::vector<LJTypeCoeff> rows,
                                           double alpha, double cutoff,
                                           std::array<double, 3> lj_weights,
                                           std::array<double, 3> coul_weights,
                                           bool tail)
    : Pair(cutoff), rows_(rows), table_(std::move(rows), cutoff), alpha_(alpha),
      coul_cutoff_(cutoff), lj_weights_(lj_weights),
      coul_weights_(coul_weights), tail_(tail) {
    if (!std::isfinite(alpha) || alpha <= 0)
        throw std::invalid_argument(
            "PairLJClass2CoulLong: provide finite positive alpha");
    for (const auto& weights : {lj_weights, coul_weights})
        for (double w : weights)
            if (!std::isfinite(w) || w < 0 || w > 1)
                throw std::invalid_argument(
                    "PairLJClass2CoulLong: special weights must be in [0,1]");
    cutoff_ = std::max(cutoff, table_.max_cutoff());
}
void PairLJClass2CoulLong::build(const BuildContext& ctx) {
    table_.build(0);
    const auto types = ctx.frame.span(kAtom_type);
    for (int i = 0; i < ctx.frame.nlocal(); ++i) {
        const int t = types[i];
        if (t < 0 || t >= table_.n_types() || table_(t, t).cut_lj == 0)
            throw std::invalid_argument(
                "PairLJClass2CoulLong: supply a diagonal row for atom type "
                + std::to_string(t));
    }
    walk_.build(ctx, lj_weights_, coul_weights_);
}
void PairLJClass2CoulLong::compute(const LaunchContext& ctx) {
    walk_.compute(ctx, table_, alpha_, coul_cutoff_ * coul_cutoff_,
                  cutoff_ * cutoff_, true, tail_,
                  potentials::class2::Repulsion{});
}
} // namespace ATV::cpu
