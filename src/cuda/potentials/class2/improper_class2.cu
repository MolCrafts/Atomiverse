/// @file cuda/potentials/class2/improper_class2.cu
/// @brief Port of LAMMPS src/CLASS2/improper_class2.cpp (e8c4c278a8),
///        ImproperClass2::compute, through the shared tuple kernel.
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

#include "atomiverse/cuda/potentials/class2/improper_class2.cuh"
#include "class2_tuples.cuh"

#include <utility>

namespace ATV::cuda {
namespace {
internal::TupleArrays<ImproperClass2Coeff> tuples(const Frame& f) {
    return {{f.impropers.atomi, f.impropers.atomj, f.impropers.atomk,
             f.impropers.atoml},
            f.impropers.type,
            f.n_impropers(),
            f.impropers.n_impropers};
}
} // namespace

struct ImproperClass2::State : internal::Class2Tuples<ImproperClass2Coeff> {};

ImproperClass2::ImproperClass2(std::vector<ImproperClass2Coeff> rows)
    : rows_(potentials::class2::prepare_rows(std::move(rows),
                                             "cuda::ImproperClass2")),
      state_(std::make_unique<State>()) {}
ImproperClass2::~ImproperClass2() = default;
ImproperClass2::ImproperClass2(ImproperClass2&&) noexcept = default;
ImproperClass2& ImproperClass2::operator=(ImproperClass2&&) noexcept = default;

void ImproperClass2::build(const BuildContext& ctx) {
    state_->build(rows_, tuples(ctx.frame), "cuda::ImproperClass2");
}

void ImproperClass2::compute(const LaunchContext& ctx) {
    state_->launch(ctx, tuples(ctx.frame), EnergyKind::Improper);
}

void ImproperClass2::destroy(const DestroyContext&) { state_->release(); }

} // namespace ATV::cuda
