// Standalone public client. Pipe stdout (logging disabled) to check.py.
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/core/log.h"
#ifdef CELL_CUDA
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
namespace backend = ATV::cuda;
using Neighbors = ATV::cuda::NeighborList;
#else
#include "atomiverse/cpu/minimize/anisotropic_cell_relax.h"
#include "atomiverse/cpu/minimize/cell_relax.h"
#include "atomiverse/cpu/minimize/joint_cell_relax.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

namespace backend = ATV::cpu;
using Neighbors = ATV::cpu::md::NeighborList<>;
#endif
using namespace ATV;
using namespace backend::minimizer;

namespace {
constexpr double xyz[][3] = {{15, 5, 6}, {1, 4, 4}};
constexpr ColKey<StorageReal> pos[] = {kAtom_x, kAtom_y, kAtom_z};
constexpr ColKey<AccReal> force[] = {kAtom_fx, kAtom_fy, kAtom_fz};

enum class Fault {
    none,
    zero_mask,
    fixed,
    scale,
    target,
    singular,
    empty_axes
};

template <class Cell>
void replay(std::string_view name, Cell& cell, BigInt budget,
            Fault fault = Fault::none) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(16);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_mass)[i] = 12;
        for (int d = 0; d < 3; ++d)
            f.span(pos[d])[i] = xyz[i][d];
    }
    if (fault == Fault::fixed || fault == Fault::zero_mask) {
        f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0,
                                          kColNone, kDynamicFieldId});
        f.span(ATV::minimizer::kAtomFixed)[0] = fault == Fault::fixed;
        f.span(ATV::minimizer::kAtomFixed)[1] = 0;
    }
    backend::minimizer::Minimize opt;
    opt.set_units(name == "reduced" ? "lj" : "metal");
    opt.set_optimizer_ref(cell);
    if (name == "lj" || name == "outside" || name == "inside") {
        const double cutoff = name == "inside" ? 2.6 : 3.2;
        backend::PairLJCut lj{0.25, 3.2, cutoff};
        lj.set_compute_stress(true);
        lj.set_energy_shift(false);
        opt.set_evaluator(std::move(lj));
        opt.set_neighbor(Neighbors{cutoff, 0.3});
    } else {
        f.clear_tag_index();
        f.rebuild_tag_index(0, 2);
        f.add_bond(1, 2, 0);
        f.build_special_list();
        opt.set_evaluator(backend::BondHarmonic{{2.0},
                                                {name == "zero"      ? 3.0
                                                 : name == "minimum" ? 3.375
                                                                     : 4.0}});
    }
    if constexpr (std::is_same_v<Cell, AnisotropicCellRelax>)
        opt.add_criterion(
            backend::StressConverged{cell.P_target, 1e-12, true, true, false});
    else
        opt.add_criterion(backend::PressureConverged{cell.P_target, 1e-12});
    if constexpr (std::is_same_v<Cell, JointIsotropicRelax>)
        opt.add_criterion(backend::ForceConverged{});
    BigInt steps;
    try {
        if (fault == Fault::singular)
            f.box = cpu::Box::orthorhombic(16, 0, 16);
        if (fault == Fault::target)
            cell.P_target = std::numeric_limits<double>::infinity();
        if (fault == Fault::scale)
            cell.max_scale = 1;
        opt.build();
        steps = opt.run(f, budget);
    } catch (const std::exception& err) {
        if (fault == Fault::none)
            throw;
        for (int d = 0; d < 3; ++d)
            if (f.box.length(d) != 16 || f.span(pos[d])[0] != xyz[0][d]
                || f.span(pos[d])[1] != xyz[1][d])
                throw std::logic_error("geometry changed on rejection");
        std::cerr << name << " rejected " << static_cast<int>(fault) << " "
                  << err.what() << '\n';
        return;
    }
    if (fault != Fault::none)
        throw std::logic_error("invalid input accepted");
    if (name == "minimum" || name == "zero") {
        const BigInt terminal = name == "zero" ? 2 : 1;
        if (steps != std::min(budget, terminal)
            || opt.converged() != (budget >= terminal))
            throw std::logic_error("wrong first terminal step");
        if (budget != (BigInt{1} << 40))
            return;
    }
    std::cout << name << ' ' << steps << ' ' << opt.converged() << ' '
              << f.meta.get(kEnergy) << ' ' << cell.pressure() << ' '
              << cell.pressure_residual();
    for (int d = 0; d < 3; ++d) {
        std::cout << ' ' << f.box.length(d);
        for (int j = 0; j < 3; ++j)
            if (d != j && f.box.cell()(d, j) != 0)
                throw std::logic_error("unexpected shear");
    }
    for (int tag = 1; tag <= 2; ++tag) {
        const int i = f.span(kAtom_tag)[0] == tag ? 0 : 1;
        if (f.span(kAtom_tag)[i] != tag)
            throw std::logic_error("lost tag");
        for (auto key : pos)
            std::cout << ' ' << f.span(key)[i];
        for (auto key : force)
            std::cout << ' ' << f.span(key)[i];
    }
    for (double w : f.meta.get(kStress))
        std::cout << ' ' << w;
    std::cout << '\n';
}
// Three independent bonds with known equilibrium lengths. The masked z
// bond remains compressed and must not prevent convergence.
void masked_equilibrium(BigInt budget) {
    cpu::Frame f(6);
    f.box = cpu::Box::cubic(16);
    for (int i = 0; i < 6; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_mass)[i] = 12;
        f.span(kAtom_type)[i] = 0;
        for (int d = 0; d < 3; ++d)
            f.span(pos[d])[i] = 1 + 4 * (i / 2) + (d == i / 2 && i % 2 ? 2 : 0);
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, 6);
    for (int d = 0; d < 3; ++d)
        f.add_bond(2 * d + 1, 2 * d + 2, d);
    f.build_special_list();
    AnisotropicCellRelax cell(0, 512);
    cell.max_scale = 0.125;
    cell.relax_z = false;
    backend::minimizer::Minimize opt;
    opt.set_units("metal");
    opt.set_optimizer_ref(cell);
    opt.set_evaluator(backend::BondHarmonic{{2, 2, 2}, {2.25, 1.75, 2.5}});
    opt.add_criterion(backend::StressConverged{0, 1e-12, true, true, false});
    opt.build();
    if (!budget) {
        if (opt.run(f, budget) || opt.converged() || f.box.length(0) != 16)
            throw std::logic_error("unexpected zero-budget move");
        return;
    }
    if (opt.run(f, budget) != 1 || !opt.converged()
        || cell.pressure_residual() != 0 || f.box.length(0) != 18
        || f.box.length(1) != 14 || f.box.length(2) != 16
        || f.meta.get(kEnergy) != 0.5 || f.meta.get(kStress)[2] != 4)
        throw std::logic_error("incorrect masked equilibrium");
}

template <class Cell>
void reject_invalid() {
    for (auto fault :
         {Fault::zero_mask, Fault::fixed, Fault::scale, Fault::target}) {
        Cell cell;
        replay(cell.name(), cell, 1, fault);
    }
}

} // namespace

int main() {
    // Initialize before CUDA registers its driver diagnostics callback.
    log_init({.console = false});
    constexpr BigInt wide = BigInt{1} << 40;
    masked_equilibrium(wide);
    std::cout << std::setprecision(17);
    IsotropicCellRelax iso(0, 256);
    iso.max_scale = 0.125;
    replay("initial", iso, 0);
    replay("iso", iso, 1);
    iso.alpha0 = 512;
    replay("minimum", iso, wide);
    AnisotropicCellRelax aniso(1602176.634 / 4096, 12);
    aniso.relax_z = false;
    replay("aniso", aniso, 1);
    aniso.P_target = 1.0 / 4096;
    replay("reduced", aniso, 1);
    JointIsotropicRelax joint(0, 0.15);
    joint.alpha0 = 256;
    joint.max_scale = 0.125;
    replay("joint", joint, 1);
    for (BigInt budget : {0, 1, 8, 31, 32, 33, 64, 65}) {
        replay("minimum", iso, budget);
        replay("zero", joint, budget);
        masked_equilibrium(budget);
    }
    replay("zero", joint, wide);
    joint.alpha0 = 0;
    joint.atom_step = 1.25;
    replay("uphill", joint, 1);
    iso.P_target = -1e6;
    replay("lj", iso, 0);
    replay("outside", iso, 1);
    replay("two", iso, 2);
    replay("four", iso, 4);
    iso.P_target = 1e6;
    iso.max_scale = 0.25;
    replay("inside", iso, 1);
    reject_invalid<IsotropicCellRelax>();
    reject_invalid<AnisotropicCellRelax>();
    reject_invalid<JointIsotropicRelax>();
    replay("box", iso, 1, Fault::singular);
    aniso.relax_x = aniso.relax_y = false;
    replay("mask", aniso, 1, Fault::empty_axes);
}
