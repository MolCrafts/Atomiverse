/// @file cuda/potentials/class2/pair_lj_class2_coul_long.cu
/// @brief Port of `PairLJClass2CoulLong::compute` (LAMMPS
///        src/CLASS2/pair_lj_class2_coul_long.cpp at e8c4c278a8) onto the
///        typed screened pair of `internal/screened_pair.cuh` with the 9-6
///        repulsion of `potentials/class2/terms.h`; init_one is
///        `potentials/class2/lj_class2_table.cpp`.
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

#include "../internal/lj_tail.cuh"
#include "../internal/screened_pair.cuh"
#include "atomiverse/cuda/potentials/class2/pair_lj_class2_coul_long.cuh"
#include "atomiverse/potentials/class2/terms.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV::cuda {
namespace {
using Repulsion = potentials::class2::Repulsion;
using Term = tile::Sum<tile::TypedLJForm<Repulsion>, tile::Coulomb>;
} // namespace

struct PairLJClass2CoulLong::State {
    internal::ScreenedTiles<Term, Repulsion> tiles;
};

PairLJClass2CoulLong::PairLJClass2CoulLong(std::vector<LJTypeCoeff> rows,
                                           double alpha, double cutoff,
                                           std::array<double, 3> lj_weights,
                                           std::array<double, 3> coul_weights,
                                           bool tail)
    : Pair(cutoff), table_(std::move(rows), cutoff), alpha_(alpha),
      cut_coul_(cutoff), tail_(tail) {
    if (!std::isfinite(alpha) || alpha <= 0)
        throw std::invalid_argument(
            "cuda::PairLJClass2CoulLong: provide finite positive alpha");
    for (int d = 0; d < 3; ++d) {
        for (double w : {lj_weights[d], coul_weights[d]})
            if (!std::isfinite(w) || w < 0 || w > 1)
                throw std::invalid_argument("cuda::PairLJClass2CoulLong: "
                                            "special weights must be in [0,1]");
        lj_[d + 1] = lj_weights[d];
        coul_[d + 1] = coul_weights[d];
    }
    cutoff_ = std::max(cutoff, table_.max_cutoff());
}
PairLJClass2CoulLong::~PairLJClass2CoulLong() = default;
PairLJClass2CoulLong::PairLJClass2CoulLong(PairLJClass2CoulLong&&) noexcept =
    default;
PairLJClass2CoulLong&
PairLJClass2CoulLong::operator=(PairLJClass2CoulLong&&) noexcept = default;

void PairLJClass2CoulLong::build(const BuildContext& ctx) {
    static const std::string who = "cuda::PairLJClass2CoulLong";
    const auto& f = ctx.frame;
    const std::vector<int> types = internal::host_types(f, who);
    if (f.n_atoms() > 0 && !f.atoms.charge)
        throw std::invalid_argument(who
                                    + ": real-space Coulomb needs the charge "
                                      "column; "
                                    + atom_field_how_to("charge"));
    table_.build(internal::type_span(types));
    const int nt = table_.n_types();
    for (int t : types)
        if (table_(t, t).cut_lj == 0)
            throw std::invalid_argument(
                who + ": supply a diagonal row for atom type "
                + std::to_string(t));
    tail_pref_ =
        tail_ ? table_.tail(internal::type_counts(types, nt)) : LJTail{};
    state_ = std::make_unique<State>();
    const potentials::CoulKernel coul{ctx.runtime.units.coulomb_constant(),
                                      alpha_, cut_coul_ * cut_coul_};
    const tile::Coulomb coulomb{coul, f.atoms.charge,
                                /*masked=*/cut_coul_ < cutoff_};
    state_->tiles.build(ctx, table_, types, lj_, coul_, who,
                        [&](const tile::TypedPairCoeff* table) {
                            return Term{{table, nt, f.atoms.type}, coulomb};
                        });
}

void PairLJClass2CoulLong::invalidate_inputs(InputChange changes,
                                             const BuildContext& ctx) {
    // Charges sit in the tiles' slot parameters, gathered at each rebuild.
    if (state_ && has_input_change(changes, InputChange::Charge))
        state_->tiles.gather(static_cast<cudaStream_t>(ctx.runtime.stream));
}

void PairLJClass2CoulLong::compute(const LaunchContext& ctx) {
    if (!internal::screened_pair_ready(ctx, "cuda::PairLJClass2CoulLong"))
        return;
    auto& f = ctx.frame;
    state_->tiles.compute(ctx, force_t(cutoff_ * cutoff_), alpha_,
                          force_t(cut_coul_ * cut_coul_));
    if (tail_)
        internal::launch_lj_tail(
            ctx.runtime.host_box, tail_pref_,
            energy_term(f.scalars, EnergyKind::Pair, ctx.energy_requested),
            ctx.stress_requested ? f.scalars->stress : nullptr,
            static_cast<cudaStream_t>(ctx.runtime.stream));
    ATV_CUDA_CHECK(cudaGetLastError());
}

void PairLJClass2CoulLong::destroy(const DestroyContext& ctx) {
    if (state_)
        state_->tiles.retract(ctx);
    state_.reset();
}

} // namespace ATV::cuda
