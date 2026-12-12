/// @file potentials/class2/lj_class2_table.h
/// @brief LJ type table of LAMMPS `lj/class2`: sixthpower mixing, 9-6
///        prefactors and the class2 tail, shared by the CPU and CUDA pairs.
#pragma once

#include "atomiverse/core/lj_type_table.h"

#include <vector>

namespace ATV {

/// @brief `LJTypeTable` with LAMMPS `PairLJClass2::init_one` semantics.
///
/// An unlisted pair mixes from the diagonals by `mix sixthpower`:
/// σ_ij = ((σ_i⁶ + σ_j⁶)/2)^{1/6}, ε_ij = 2√(ε_iε_j) σ_i³σ_j³/(σ_i⁶ + σ_j⁶),
/// r_c,ij = ((r_c,i⁶ + r_c,j⁶)/2)^{1/6}. The records hold
/// lj1 = 18εσ⁹, lj2 = 18εσ⁶, lj3 = 2εσ⁹, lj4 = 3εσ⁶, so with r3inv = r⁻³,
/// r6inv = r⁻⁶: F·r̂/r = r⁻² r6inv (lj1 r3inv − lj2) and
/// E = r6inv (lj3 r3inv − lj4). No energy shift (the workload's
/// `pair_modify shift no`), no r⁻⁴ term.
class LJClass2TypeTable : public LJTypeTable {
  public:
    using LJTypeTable::LJTypeTable;

    /// @brief Resolve every ordered pair of `max(n_types, named_types())`
    ///        types.
    /// @param n_types Minimum type count to cover [dimensionless].
    void build(int n_types);

    /// @brief Class2 tail prefactors over global type counts (LAMMPS
    ///        `PairLJClass2::init_one`): with C = 2π N_i N_j ε σ⁶ / r_c⁶,
    ///        etail_ij = C (σ³ − 3 r_c³)/3 and ptail_ij = C (σ³ − 2 r_c³).
    /// @param counts Global atom count of each type [dimensionless].
    /// @return Energy and virial prefactors [energy·length³].
    LJTail tail(const std::vector<double>& counts) const;
};

} // namespace ATV
