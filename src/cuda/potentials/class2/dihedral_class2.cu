/// @file cuda/potentials/class2/dihedral_class2.cu
/// @brief Class2 dihedral through the shared tuple kernel.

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
