/// @file cuda/potentials/class2/bond_class2.cu
/// @brief Port of LAMMPS src/CLASS2/bond_class2.cpp (e8c4c278a8),
///        BondClass2::compute, through the shared tuple kernel.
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

#include "atomiverse/cuda/potentials/class2/bond_class2.cuh"
#include "class2_tuples.cuh"

#include <utility>

namespace ATV::cuda {
namespace {
internal::TupleArrays<BondClass2Coeff> tuples(const Frame& f) {
    return {{f.bonds.atomi, f.bonds.atomj},
            f.bonds.type,
            f.n_bonds(),
            f.bonds.n_bonds};
}
} // namespace

struct BondClass2::State : internal::Class2Tuples<BondClass2Coeff> {};

BondClass2::BondClass2(std::vector<BondClass2Coeff> rows)
    : rows_(potentials::class2::prepare_rows(std::move(rows),
                                             "cuda::BondClass2")),
      state_(std::make_unique<State>()) {}
BondClass2::~BondClass2() = default;
BondClass2::BondClass2(BondClass2&&) noexcept = default;
BondClass2& BondClass2::operator=(BondClass2&&) noexcept = default;

void BondClass2::build(const BuildContext& ctx) {
    state_->build(rows_, tuples(ctx.frame), "cuda::BondClass2");
}

void BondClass2::compute(const LaunchContext& ctx) {
    state_->launch(ctx, tuples(ctx.frame), EnergyKind::Bond);
}

void BondClass2::destroy(const DestroyContext&) { state_->release(); }

} // namespace ATV::cuda
