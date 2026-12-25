/// @file cpu/potentials/periodic_torsion.h
/// @brief `PeriodicTorsionSet` — the shared kernel of every periodic 4-body
///        style: V = Σ_m K_m (1 + cos(n_m φ − δ_m)).
///
/// Three LAMMPS styles are this one sum with different parameter shapes:
///
/// | Style | Terms per type | Topology |
/// |---|---|---|
/// | `dihedral_style charmm` (weight 0) | one `{K, n, δ}` | dihedrals |
/// | `dihedral_style fourier` | `m` × `{K, n, δ}` | dihedrals |
/// | `improper_style cvff` | one `{K, n, δ ∈ {0, π}}` (`d = ±1`) | impropers |
///
/// Each concrete component owns one set as a member; the set owns the
/// resolved-tuple cache, thread force scratch and drop tally, so the three
/// styles share one loop without an intermediate base class (Kind depth
/// stays `Concrete → Dihedral/Improper → Component`).
#pragma once

#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/charmm14.h"
#include "atomiverse/core/periodic_torsion.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV {
namespace cpu {
class DihedralCharmm;
class Runtime;

using ATV::TorsionTerm;

namespace md {

/// @brief Per-type periodic torsion terms + the bonded loop that sums them.
class PeriodicTorsionSet {
  public:
    /// @brief Which per-atom topology columns the set walks.
    enum class Topology { Dihedral, Improper };

    /// @param terms Terms per type (index = 0-based type id); a type with no
    ///        terms, or only K = 0 terms, contributes exactly nothing.
    /// @param topology Dihedral or improper columns (owner = atom 2).
    /// @param style Name used in error messages and drop reports.
    /// @throws std::invalid_argument on an empty table, a non-finite K or δ,
    ///         or a multiplicity outside [0, 6].
    PeriodicTorsionSet(std::vector<std::vector<TorsionTerm>> terms,
                       Topology topology, const char* style);

    /// @brief Skip the virial when nothing consumes stress.
    /// @param on true to accumulate the 4-body virial when requested.
    void set_compute_stress(bool on) { compute_stress_ = on; }

    /// @brief Allocate per-thread force scratch for the Frame's capacity.
    /// @param ctx Build context.
    void build(const BuildContext& ctx);

    /// @brief Add energy [eV] (to `kEnergy` and the style's key), forces
    ///        [eV/Å] and, when requested, the virial [eV] to the Frame.
    /// @param ctx Launch context.
    void compute(const LaunchContext& ctx);

    /// @brief Report dropped tuples and release scratch.
    void destroy();

  private:
    void rebuild_tuples_(const LaunchContext& ctx);

    friend class ATV::cpu::DihedralCharmm;
    friend class ATV::cpu::Runtime;
    ATV::internal::Charmm14 endpoint_;
    TorsionTable table_;

    Topology topology_;
    const char* style_;
    bool compute_stress_ = true;

    DropTally drops_;
    BondedTupleCache cache_;
};

} // namespace md
} // namespace cpu
} // namespace ATV
