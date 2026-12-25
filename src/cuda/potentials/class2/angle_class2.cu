/// @file cuda/potentials/class2/angle_class2.cu
/// @brief Port of LAMMPS src/CLASS2/angle_class2.cpp (e8c4c278a8),
///        AngleClass2::compute, through the shared tuple kernel.
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation. Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software. This software is distributed under
   the GNU General Public License.
   Contributing author: Eric Simon (Cray)
------------------------------------------------------------------------- */

#include "atomiverse/cuda/potentials/class2/angle_class2.cuh"
#include "class2_tuples.cuh"

#include <utility>

namespace ATV::cuda {
namespace {
internal::TupleArrays<AngleClass2Coeff> tuples(const Frame& f) {
    return {{f.angles.atomi, f.angles.atomj, f.angles.atomk},
            f.angles.type,
            f.n_angles(),
            f.angles.n_angles};
}
} // namespace

struct AngleClass2::State : internal::Class2Tuples<AngleClass2Coeff> {};

AngleClass2::AngleClass2(std::vector<AngleClass2Coeff> rows)
    : rows_(potentials::class2::prepare_rows(std::move(rows),
                                             "cuda::AngleClass2")),
      state_(std::make_unique<State>()) {}
AngleClass2::~AngleClass2() = default;
AngleClass2::AngleClass2(AngleClass2&&) noexcept = default;
AngleClass2& AngleClass2::operator=(AngleClass2&&) noexcept = default;

void AngleClass2::build(const BuildContext& ctx) {
    state_->build(rows_, tuples(ctx.frame), "cuda::AngleClass2");
}

void AngleClass2::compute(const LaunchContext& ctx) {
    state_->launch(ctx, tuples(ctx.frame), EnergyKind::Angle);
}

void AngleClass2::destroy(const DestroyContext&) { state_->release(); }

} // namespace ATV::cuda
