/// @file cpu/task/internal/potential_builders.h
/// @brief Typed real-space params -> the components they mirror.
///
/// Used where several setters construct the same component and must agree on the table form, the
/// special-bond weights, the energy shift, the tail and the Coulomb constant (`PairLJCut`,
/// `PairCoulCut`, `CoulLong`, `PairLJCutCoulLong`), and for `PairBornParams`: the codec has no
/// vector of
/// structs, so its coefficient table crosses the wire as parallel vectors and is transposed back into
/// `cpu::BornTypeCoeff` rows here. Other mirrors pass their fields directly to a constructor.
/// `cpu::PairBorn` from the coefficient rows directly.
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "atomiverse/cpu/potentials/coul_long.h"
#include "atomiverse/cpu/potentials/pair_born.h"
#include "atomiverse/cpu/potentials/pair_coul_cut.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_coul_long.h"
#include "atomiverse/cpu/task/task_spec.h"

namespace ATV::cpu::task::internal
{

/// @brief Transpose the parallel-vector Born mirror into coefficient rows.
///
/// Row `k` of the returned table is
/// `{type_i[k], type_j[k], A[k], rho[k], sigma[k], C[k], D[k]}`, the field order of
/// `cpu::BornTypeCoeff`. The seven vectors must have the same length.
///
/// Type keys are frame `kAtom_type` values as-is (the force-field type index,
/// molpy `atoms.type_id`) and are not renumbered.
///
/// @param p Typed Born mirror (per-row A [eV], ρ [Å], σ [Å], C [eV·Å⁶],
///          D [eV·Å⁸] and the two type keys).
/// @return One `BornTypeCoeff` per row, in the mirror's row order.
/// @throws std::invalid_argument When the seven vectors differ in length.
inline std::vector<cpu::BornTypeCoeff> born_table(const PairBornParams& p)
{
    const std::size_t rows = p.type_i.size();
    if (p.type_j.size() != rows || p.A.size() != rows || p.rho.size() != rows || p.sigma.size() != rows ||
        p.C.size() != rows || p.D.size() != rows)
    {
        throw std::invalid_argument("PairBorn: the type_i/type_j/A/rho/sigma/C/D vectors are one "
                                    "coefficient table seen column-wise and must all have the same "
                                    "length; got type_i=" +
                                    std::to_string(rows) + ", type_j=" + std::to_string(p.type_j.size()) +
                                    ", A=" + std::to_string(p.A.size()) + ", rho=" + std::to_string(p.rho.size()) +
                                    ", sigma=" + std::to_string(p.sigma.size()) + ", C=" + std::to_string(p.C.size()) +
                                    ", D=" + std::to_string(p.D.size()));
    }
    std::vector<cpu::BornTypeCoeff> table;
    table.reserve(rows);
    for (std::size_t k = 0; k < rows; ++k)
        table.push_back(cpu::BornTypeCoeff{p.type_i[k], p.type_j[k], p.A[k], p.rho[k], p.sigma[k], p.C[k], p.D[k]});
    return table;
}

/// @brief The `cpu::PairBorn` a `PairBornParams` mirror describes.
///
/// One factory for every path that constructs the style (launcher replay and
/// the Python setters), so the energy shift and the tail reach all of them.
/// The multi-type constructor covers the single-type one as a one-row table.
///
/// @param p Typed Born mirror (`born_table` rows, cutoff [Å], flags).
/// @return The configured component.
/// @throws std::invalid_argument on mismatched columns or bad rows.
inline cpu::PairBorn make_pair_born(const PairBornParams& p)
{
    cpu::PairBorn pair{born_table(p), p.cutoff};
    pair.set_energy_shift(p.energy_shift);
    pair.set_tail_correction(p.tail);
    return pair;
}

/// @brief The `cpu::PairLJCut` a `PairLJCutParams` mirror describes.
///
/// One factory for every path that constructs the style (launcher replay,
/// the Python MD / Minimize / MC / vibration setters): one switch between the
/// single-type and per-type constructors (rule in `PairLJCutParams::typed`),
/// so the table form, the special-bond weights, the energy shift and the tail
/// reach all of them alike and no path can install a different Hamiltonian.
///
/// @param p Typed mirror (ε [eV], σ [Å], cutoff [Å], 1-2/1-3/1-4 weights,
///          LJ rows, r⁻⁴ rows, tail and shift flags).
/// @return The configured component.
/// @throws std::invalid_argument on an ambiguous mirror or bad rows.
template <class Pair = cpu::PairLJCut>
Pair make_pair_lj_cut(const PairLJCutParams& p)
{
    auto pair = [&]() -> Pair {
        if (!p.typed())
            return Pair{p.epsilon, p.sigma, p.cutoff};
        if constexpr (std::is_same_v<Pair, cpu::PairLJCut>)
        {
            return Pair{p.coeffs, p.cutoff, p.mix};
        }
        else
        {
            if (p.mix != LJCutMix::arithmetic)
                throw std::invalid_argument("This backend supports only arithmetic LJ mixing");
            return Pair{p.coeffs, p.cutoff};
        }
    }();
    if (!p.r4.empty())
        pair.set_r4_attraction(p.r4);
    pair.set_special_bonds(p.s12, p.s13, p.s14);
    pair.set_energy_shift(p.energy_shift);
    pair.set_tail_correction(p.tail);
    return pair;
}

/// @brief Restore a truncated Coulomb pair on either backend.
/// @param p Typed mirror.
/// @return The configured component.
template <class Pair = cpu::PairCoulCut>
Pair make_pair_coul_cut(const PairCoulCutParams& p)
{
    Pair pair{p.cutoff};
    pair.set_special_bonds(p.s12, p.s13, p.s14);
    if (p.coulomb)
        pair.set_coulomb_constant(*p.coulomb);
    return pair;
}

/// @brief Restore the screened pair and its bare Coulomb corrections.
/// @param p Ewald split, cutoff and dimensionless shell weights.
/// @return Real-space evaluator for the matching reciprocal solver.
template <class Pair = cpu::CoulLong>
Pair make_coul_long(const CoulLongParams& p)
{
    Pair pair{p.alpha, p.cutoff};
    pair.set_special_bonds(p.s12, p.s13, p.s14);
    return pair;
}

/// @brief The `cpu::PairLJCutCoulLong` a `PairLJCutCoulLongParams` mirror
///        describes (same call sites as `make_pair_lj_cut`).
///
/// @param p Typed mirror (LJ rows, α [1/Å], cutoff [Å], six special
///          weights, shift flag, r⁻⁴ rows).
/// @return The configured component.
/// @throws std::invalid_argument on bad rows or a non-positive α / cutoff.
template <class Pair = cpu::PairLJCutCoulLong>
Pair make_pair_lj_cut_coul_long(const PairLJCutCoulLongParams& p)
{
    auto pair = [&]() -> Pair {
        if constexpr (std::is_same_v<Pair, cpu::PairLJCutCoulLong>)
        {
            return Pair{p.coeffs, p.alpha, p.cutoff, p.mix};
        }
        else
        {
            if (p.mix != LJCutMix::arithmetic)
                throw std::invalid_argument("This backend supports only arithmetic LJ mixing");
            return Pair{p.coeffs, p.alpha, p.cutoff};
        }
    }();
    pair.set_special_bonds(p.lj12, p.lj13, p.lj14, p.c12, p.c13, p.c14);
    pair.set_energy_shift(p.energy_shift);
    pair.set_tail_correction(p.tail);
    pair.set_force_switch(p.switch_inner);
    pair.set_potential_switch(p.potential_switch);
    if (!p.r4.empty())
        pair.set_r4_attraction(p.r4);
    return pair;
}

} // namespace ATV::cpu::task::internal
