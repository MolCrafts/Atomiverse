/// @brief Shared CPU half-list walk and special-tier cache for screened LJ styles.
#pragma once
#include "atomiverse/core/lj_type_table.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
namespace ATV::cpu::internal {
/// GROMACS force-switch polynomial of one type pair, summed over the r⁻¹²
/// and r⁻⁶ terms (all zero: no LJ site). Between the switch radius r₁ and the
/// pair cutoff the force gains A (r − r₁)² + B (r − r₁)³; the energy gains the
/// matching integral, and `energy_offset` makes it vanish at the cutoff.
struct LJForceSwitch {
    /// −C of GROMACS, added everywhere inside the cutoff [eV].
    double energy_offset = 0;
    double quadratic_force = 0; ///< A [eV/Å³].
    double cubic_force = 0;     ///< B [eV/Å⁴].
};

class ScreenedLJWalk {
  public:
    /// @param list_every_special Tag every bonded pair, including tiers
    ///        whose weights are both 1, so a force switch can skip them.
    void build(const BuildContext& ctx, std::array<double, 3> lj,
               std::array<double, 3> coul, bool list_every_special = false);
    template <class Table, class Repulsion>
    void compute(const LaunchContext& ctx, const Table& table, double alpha,
                 double coul_sq, double cut_sq, bool stress, bool tail,
                 Repulsion repulsion, const LJForceSwitch* switches = nullptr,
                 double switch_inner = 0);
    void destroy();
    void invalidate_tail() { tail_ready_ = false; }
    std::size_t memory_bytes() const;

  private:
    void rebuild_filtered_list(const Frame&, const md::PairList&);
    bool any_special_ = false;
    bool list_every_special_ = false;
    double tier_lj_[4] = {1, 1, 1, 1}, tier_coul_[4] = {1, 1, 1, 1};
    bool tail_ready_ = false;
    double etail_pref_ = 0, ptail_pref_ = 0;
    const md::PairList* types_source_ = nullptr;
    unsigned long long types_version_ = 0;
    /// Owner row → (partner tag, tier) CSR from kAtom_special, rebuilt with
    /// the pair list (sort / migration reorder rows). Tier 1/2/3 = 1-2/1-3/
    /// 1-4, listed nearest tier first so the first match wins as in LAMMPS.
    std::vector<int> special_off_;
    std::vector<TagInt> special_tag_;
    std::vector<std::uint8_t> special_tier_;
    int n_threads_ = 1;

    /// Parallel to PairList::neighbors[] (no compact copy): the pair's tier,
    /// 0 for an ordinary pair. One byte per pair instead of two floats.
    std::vector<std::uint8_t> pair_tier_;
    // Null source denotes an unbuilt cache; version zero is a valid list.
    const md::PairList* scale_source_ = nullptr;
    unsigned long long scale_version_ = 0;
    md::PairLoop loop_; ///< shared CPU pair walk (cached row partition)
};

} // namespace ATV::cpu::internal
