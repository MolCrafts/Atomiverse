/// @file cuda/potentials/class2/dihedral_class2.cu
/// @brief Port of LAMMPS src/CLASS2/dihedral_class2.cpp (e8c4c278a8),
///        DihedralClass2::compute, through the shared tuple kernel.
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

#include "atomiverse/cuda/potentials/class2/dihedral_class2.cuh"
#include "class2_tuples.cuh"

#include <utility>

namespace ATV::cuda {
namespace {
internal::TupleArrays<DihedralClass2Coeff> tuples(const Frame& f) {
    return {{f.dihedrals.atomi, f.dihedrals.atomj, f.dihedrals.atomk,
             f.dihedrals.atoml},
            f.dihedrals.type,
            f.n_dihedrals(),
            f.dihedrals.n_dihedrals};
}
} // namespace

struct DihedralClass2::State : internal::Class2Tuples<DihedralClass2Coeff> {};

DihedralClass2::DihedralClass2(std::vector<DihedralClass2Coeff> rows)
    : rows_(potentials::class2::prepare_rows(std::move(rows),
                                             "cuda::DihedralClass2")),
      state_(std::make_unique<State>()) {}
DihedralClass2::~DihedralClass2() = default;
DihedralClass2::DihedralClass2(DihedralClass2&&) noexcept = default;
DihedralClass2& DihedralClass2::operator=(DihedralClass2&&) noexcept = default;

void DihedralClass2::build(const BuildContext& ctx) {
    state_->build(rows_, tuples(ctx.frame), "cuda::DihedralClass2");
}

void DihedralClass2::compute(const LaunchContext& ctx) {
    state_->launch(ctx, tuples(ctx.frame), EnergyKind::Dihedral);
}

void DihedralClass2::destroy(const DestroyContext&) { state_->release(); }

} // namespace ATV::cuda
