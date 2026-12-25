/// @file cuda/potentials/pair_lj_cut_coul_long.cu
/// @brief lj/cut/coul/long on the cluster-tile engine, plus the sparse
///        Ewald special-bond exception correction.
/// Algorithm reference: OpenMM nonbonded.cu, findInteractingBlocks.cu and
/// nonbondedExceptions.cc,
/// commit 3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e. Uses the published ideas
/// of parameter fusion, warp data exchange and a separate exception pass;
/// implementation is ATV-native, with no copied OpenMM source.
/// Typed LJ follows LAMMPS `lj/cut/coul/long` `init_one` semantics through
/// the shared `core/lj_type_table.h` (provenance there); each typed pair reads
/// its record from a read-only device table (LAMMPS `lib/gpu` keeps per-type
/// lj1..lj4 / cutsq / offset the same way). The exception pass applies the
/// LAMMPS `PairLJCutCoulLong::compute` cutoffs (`src/KSPACE/
/// pair_lj_cut_coul_long.cpp`, checkout `e8c4c278a8`): LJ only for
/// r² < cut_ljsq(i, j), Coulomb including the −(1 − factor_coul) qq/r
/// correction only for r² < cut_coulsq. The LJ tail correction is the LAMMPS
/// `init_one` etail/ptail (`core/lj_type_table.h`) applied as in
/// `src/compute_pe.cpp` (etail/V) and `ComputePressure::virial_compute`
/// (`src/compute_pressure.cpp`, ptail/V on the diagonal):
///
///   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
///   https://www.lammps.org/, Sandia National Laboratories
///   LAMMPS development team: developers@lammps.org
///
///   Copyright (2003) Sandia Corporation.  Under the terms of Contract
///   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
///   certain rights in this software.  This software is distributed under
///   the GNU General Public License.

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/lj_force_switch.h"
#include "atomiverse/core/lj_type_table.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/energy_term.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_kernel.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut_coul_long.cuh"
#include "internal/cluster_tile.cuh"
#include "internal/lj_tail.cuh"
#include "internal/screened_pair.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace ATV::cuda {
namespace {
// Preserve the unshifted table for the sparse listed-pair pass.
struct SwitchRow {
    force_t a, b, offset;
};

struct SwitchedLJ : tile::TypedLJ {
    const SwitchRow* rows;
    force_t inner;

    __device__ tile::Contribution pair(force_t r2, Param i, Param j) const {
        const auto k = static_cast<std::size_t>(i.type) * n_types + j.type;
        auto out = tile::typed_lj(table + k, r2, force_t(1));
        if (r2 < __ldg(&table[k].cut_ljsq)) {
            const auto sw = rows[k];
            out.energy += sw.offset;
            if (r2 > inner * inner) {
                const force_t inv = rsqrt(r2);
                const force_t x = r2 * inv - inner;
                out.fpair += x * x * (sw.a + x * sw.b) * inv;
                out.energy -= x * x * x * (sw.a / 3 + x * sw.b / 4);
            }
        }
        return out;
    }
};

using SwitchedTerm = tile::Sum<SwitchedLJ, tile::Coulomb>;
using TypedTerm = tile::Sum<tile::TypedLJ, tile::Coulomb>;
using FusedTerm = tile::Sum<tile::LorentzBerthelotLJ, tile::Coulomb>;
} // namespace

struct PairLJCutCoulLong::State {
    // Per-atom (σ/2, 2√ε) of the Lorentz–Berthelot tile; table otherwise.
    force_t* sigma = nullptr;
    force_t* epsilon = nullptr;
    SwitchRow* switches = nullptr;
    template <class Term>
    using Tiles = internal::ScreenedTiles<Term, tile::Repulsion126>;
    std::variant<Tiles<FusedTerm>, Tiles<TypedTerm>, Tiles<SwitchedTerm>> tiles;
    ~State() {
        cudaFree(sigma);
        cudaFree(epsilon);
        cudaFree(switches);
    }
};
PairLJCutCoulLong::PairLJCutCoulLong(std::vector<LJTypeCoeff> coeffs,
                                     double alpha, double cutoff)
    : Pair(cutoff),
      // Refuses an empty table, a bad row and a non-positive cutoff.
      table_(std::move(coeffs), cutoff), alpha_(alpha), cut_coul_(cutoff) {
    if (!std::isfinite(alpha) || alpha <= 0)
        throw std::invalid_argument(
            "cuda::PairLJCutCoulLong: positive finite alpha required");
    refresh_cutoff_();
    // Same default as cpu::PairLJCutCoulLong.
    set_special_bonds_amber();
}
PairLJCutCoulLong::~PairLJCutCoulLong() = default;
PairLJCutCoulLong::PairLJCutCoulLong(PairLJCutCoulLong&&) noexcept = default;
PairLJCutCoulLong&
PairLJCutCoulLong::operator=(PairLJCutCoulLong&&) noexcept = default;

void PairLJCutCoulLong::refresh_cutoff_() {
    // LAMMPS init_one returns max(cut_lj[i][j], cut_coul); the neighbor list
    // and the tile cutoff test cover the largest of those.
    cutoff_ = std::max(cut_coul_, table_.max_cutoff());
}
PairLJCutCoulLong& PairLJCutCoulLong::set_special_bonds_amber() & {
    // LAMMPS `special_bonds amber`
    return set_special_bonds(0.0, 0.0, 0.5, 0.0, 0.0, 5.0 / 6.0);
}
PairLJCutCoulLong PairLJCutCoulLong::set_special_bonds_amber() && {
    set_special_bonds_amber();
    return std::move(*this);
}
PairLJCutCoulLong&
PairLJCutCoulLong::set_special_bonds(double lj12, double lj13, double lj14,
                                     double c12, double c13, double c14) & {
    for (double w : {lj12, lj13, lj14, c12, c13, c14})
        if (!std::isfinite(w))
            throw std::invalid_argument(
                "cuda::PairLJCutCoulLong: special-bond weights must be finite");
    lj_[1] = lj12;
    lj_[2] = lj13;
    lj_[3] = lj14;
    coul_[1] = c12;
    coul_[2] = c13;
    coul_[3] = c14;
    return *this;
}
PairLJCutCoulLong PairLJCutCoulLong::set_special_bonds(double lj12, double lj13,
                                                       double lj14, double c12,
                                                       double c13,
                                                       double c14) && {
    set_special_bonds(lj12, lj13, lj14, c12, c13, c14);
    return std::move(*this);
}
PairLJCutCoulLong& PairLJCutCoulLong::set_energy_shift(bool on) & {
    shift_ = on;
    return *this;
}
PairLJCutCoulLong PairLJCutCoulLong::set_energy_shift(bool on) && {
    shift_ = on;
    return std::move(*this);
}
PairLJCutCoulLong& PairLJCutCoulLong::set_type_coeff(const LJTypeCoeff& row) & {
    table_.set_coeff(row);
    refresh_cutoff_();
    return *this;
}
PairLJCutCoulLong PairLJCutCoulLong::set_type_coeff(const LJTypeCoeff& row) && {
    set_type_coeff(row);
    return std::move(*this);
}
PairLJCutCoulLong& PairLJCutCoulLong::set_tail_correction(bool on) & {
    tail_ = on;
    return *this;
}
PairLJCutCoulLong PairLJCutCoulLong::set_tail_correction(bool on) && {
    tail_ = on;
    return std::move(*this);
}
PairLJCutCoulLong&
PairLJCutCoulLong::set_r4_attraction(std::vector<R4TypeCoeff> rows) & {
    table_.set_r4(std::move(rows));
    refresh_cutoff_();
    return *this;
}
PairLJCutCoulLong
PairLJCutCoulLong::set_r4_attraction(std::vector<R4TypeCoeff> rows) && {
    set_r4_attraction(std::move(rows));
    return std::move(*this);
}

PairLJCutCoulLong& PairLJCutCoulLong::set_force_switch(double inner) & {
    if (!std::isfinite(inner) || inner < 0)
        throw std::invalid_argument(
            "PairLJCutCoulLong: force-switch radius must be finite and >= 0");
    switch_inner_ = inner;
    return *this;
}
PairLJCutCoulLong PairLJCutCoulLong::set_force_switch(double inner) && {
    set_force_switch(inner);
    return std::move(*this);
}

void PairLJCutCoulLong::build(const BuildContext& ctx) {
    static const std::string who = "cuda::PairLJCutCoulLong";
    const auto& f = ctx.frame;
    const std::vector<int> types = internal::host_types(f, who);
    state_ = std::make_unique<State>();
    auto& s = *state_;
    const int n = f.n_atoms();
    // LAMMPS init_one over every type the Frame carries; a type no row
    // names has no LJ site.
    const bool switched = switch_inner_ > 0;
    if (switched && tail_)
        throw std::invalid_argument("cuda::PairLJCutCoulLong: LJ tail "
                                    "correction requires a hard cutoff");
    table_.build(internal::type_span(types), shift_ && !switched);
    const int nt = table_.n_types();
    // LAMMPS init_one tail over this build's global type counts.
    tail_pref_ =
        tail_ ? table_.tail(internal::type_counts(types, nt)) : LJTail{};
    // The per-atom (sigma/2, 2 sqrt(eps)) tile form reproduces the table
    // only for pure Lorentz-Berthelot diagonals at one cutoff (which is the
    // Coulomb cutoff, so the shift offset is per-atom computable too).
    typed_ = switched || !table_.lorentz_berthelot_uniform();
    // Ordinary tile force excludes every exception. The sparse pass restores
    // the scaled LJ / r^-4 and the real-space Ewald exclusion correction
    // into the partial slots after the tiles.
    const potentials::CoulKernel coul{ctx.runtime.units.coulomb_constant(),
                                      alpha_, cut_coul_ * cut_coul_};
    const tile::Coulomb coulomb{coul, f.atoms.charge,
                                /*masked=*/typed_ && cut_coul_ < cutoff_};
    if (switched) {
        std::vector<SwitchRow> rows;
        rows.reserve(table_.pairs().size());
        for (const auto& row : table_.pairs()) {
            const ATV::internal::LJForceSwitch sw(row, switch_inner_);
            rows.push_back({force_t(sw.quadratic_force),
                            force_t(sw.cubic_force),
                            force_t(sw.energy_offset)});
        }
        internal::upload_rows(s.switches, rows);
        s.tiles.emplace<State::Tiles<SwitchedTerm>>().build(
            ctx, table_, types, lj_, coul_, who,
            [&](const tile::TypedPairCoeff* table) {
                return SwitchedTerm{{{table, nt, f.atoms.type},
                                     s.switches,
                                     force_t(switch_inner_)},
                                    coulomb};
            },
            /*list_all=*/true);
        return;
    }
    if (typed_) {
        s.tiles.emplace<State::Tiles<TypedTerm>>().build(
            ctx, table_, types, lj_, coul_, who,
            [&](const tile::TypedPairCoeff* table) {
                return TypedTerm{{table, nt, f.atoms.type}, coulomb};
            });
        return;
    }
    std::vector<force_t> sig(n), eps(n);
    for (int i = 0; i < n; ++i) {
        const LJPairCoeff& d = table_(types[i], types[i]);
        sig[i] = force_t(d.sigma * 0.5);
        eps[i] = force_t(2 * std::sqrt(d.epsilon));
    }
    internal::upload_rows(s.sigma, sig);
    internal::upload_rows(s.epsilon, eps);
    std::get<State::Tiles<FusedTerm>>(s.tiles).build(
        ctx, table_, types, lj_, coul_, who, [&](const tile::TypedPairCoeff*) {
            return FusedTerm{{s.sigma, s.epsilon,
                              force_t(1.0 / (cut_coul_ * cut_coul_)), shift_},
                             coulomb};
        });
}

void PairLJCutCoulLong::invalidate_inputs(InputChange changes,
                                          const BuildContext& ctx) {
    // Charges sit in the tiles' slot parameters, gathered at each rebuild.
    if (!state_ || !has_input_change(changes, InputChange::Charge))
        return;
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    std::visit([&](auto& tiles) { tiles.gather(stream); }, state_->tiles);
}

void PairLJCutCoulLong::compute(const LaunchContext& ctx) {
    if (!internal::screened_pair_ready(ctx, "cuda::PairLJCutCoulLong"))
        return;
    auto& s = *state_;
    auto& f = ctx.frame;
    // Typed tiles test each pair's own LJ / r^-4 cutoff and the Coulomb one
    // inside the reported (largest) cutoff. The per-atom Lorentz-Berthelot
    // tile has no per-pair test: every interacting LJ pair of such a table
    // sits at the global cutoff, which is the Coulomb cutoff, so that is its
    // pair cutoff. The reported cutoff can only be larger through epsilon = 0
    // rows, which must not extend Coulomb (or any LJ pair) beyond cut_coul.
    const double pair_cut = typed_ ? cutoff_ : cut_coul_;
    const force_t cut2 = force_t(pair_cut * pair_cut);
    const force_t coul_cut2 = force_t(cut_coul_ * cut_coul_);
    std::visit(
        [&](auto& tiles) { tiles.compute(ctx, cut2, alpha_, coul_cut2); },
        s.tiles);
    if (tail_)
        internal::launch_lj_tail(
            ctx.runtime.host_box, tail_pref_,
            energy_term(f.scalars, EnergyKind::Pair, ctx.energy_requested),
            ctx.stress_requested ? f.scalars->stress : nullptr,
            static_cast<cudaStream_t>(ctx.runtime.stream));
    ATV_CUDA_CHECK(cudaGetLastError());
}

int PairLJCutCoulLong::packed_tiles() const {
    if (!state_)
        return 0;
    return std::visit([](const auto& tiles) { return tiles.packed_tiles(); },
                      state_->tiles);
}

int PairLJCutCoulLong::valid_tiles() const {
    if (!state_)
        return 0;
    return std::visit([](const auto& tiles) { return tiles.valid_tiles(); },
                      state_->tiles);
}

bool PairLJCutCoulLong::typed_kernel() const { return typed_; }

void PairLJCutCoulLong::destroy(const DestroyContext& ctx) {
    // Detach the rebuild hook while the neighbor list is certainly alive.
    if (state_)
        std::visit([&](auto& tiles) { tiles.retract(ctx); }, state_->tiles);
    state_.reset();
}
} // namespace ATV::cuda
