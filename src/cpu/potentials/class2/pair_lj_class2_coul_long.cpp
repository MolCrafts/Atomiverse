/// @brief Port of compute and init_one in LAMMPS src/CLASS2/pair_lj_class2_coul_long.cpp at e8c4c278a8.
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#include "atomiverse/cpu/potentials/class2/pair_lj_class2_coul_long.h"
#include "../internal/screened_lj_compute.h"
#include <numbers>
namespace ATV::cpu {
void PairLJClass2CoulLong::Table::build() {
    resolve(
        named_types(), false,
        [](const LJPairCoeff& a, const LJPairCoeff& b, LJPairCoeff& p) {
            const double a3 = std::pow(a.sigma, 3), b3 = std::pow(b.sigma, 3);
            const double sum = a3 * a3 + b3 * b3;
            p.sigma = std::pow(0.5 * sum, 1. / 6);
            p.epsilon = 2 * std::sqrt(a.epsilon * b.epsilon) * a3 * b3 / sum;
            p.cut_lj = std::pow(
                0.5 * (std::pow(a.cut_lj, 6) + std::pow(b.cut_lj, 6)), 1. / 6);
        },
        [](LJPairCoeff& p, bool) {
            const double e6 = p.epsilon * std::pow(p.sigma, 6);
            const double e9 = e6 * std::pow(p.sigma, 3);
            p.lj1 = 18 * e9;
            p.lj2 = 18 * e6;
            p.lj3 = 2 * e9;
            p.lj4 = 3 * e6;
        });
}
LJTail
PairLJClass2CoulLong::Table::tail(const std::vector<double>& counts) const {
    return sum_tail(
        counts,
        [](double e, double sigma, double rc, double ni, double nj) -> LJTail {
            if (e == 0)
                return {};
            const double s3 = std::pow(sigma, 3), c3 = std::pow(rc, 3);
            const double c =
                2 * std::numbers::pi * ni * nj * e * s3 * s3 / (c3 * c3);
            return {c * (s3 - 3 * c3) / 3, c * (s3 - 2 * c3)};
        });
}

PairLJClass2CoulLong::PairLJClass2CoulLong(std::vector<LJTypeCoeff> rows,
                                           double alpha, double cutoff,
                                           std::array<double, 3> lj_weights,
                                           std::array<double, 3> coul_weights,
                                           bool tail)
    : Pair(cutoff), table_(std::move(rows), cutoff), alpha_(alpha),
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
    table_.build();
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
                  [](double r6inv) { return std::sqrt(r6inv); });
}
} // namespace ATV::cpu
