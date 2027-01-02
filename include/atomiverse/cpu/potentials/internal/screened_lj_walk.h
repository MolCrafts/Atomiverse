/// @brief Shared CPU half-list walk and special-tier cache for screened LJ styles.
#pragma once
#include "atomiverse/core/internal/lj_force_switch.h"
#include "atomiverse/core/internal/lj_potential_switch.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
namespace ATV::cpu::internal
{
using ATV::internal::LJForceSwitch;

class ScreenedLJWalk
{
  public:
    /// @param list_every_special Tag every bonded pair, including tiers
    ///        whose weights are both 1, so a switch can skip them.
    void build(const BuildContext& ctx, std::array<double, 3> lj, std::array<double, 3> coul,
               bool list_every_special = false);
    template <class Table, class Repulsion>
    void compute(const LaunchContext& ctx, const Table& table, double alpha, double coul_sq, double cut_sq, bool stress,
                 bool tail, Repulsion repulsion, const LJForceSwitch* switches = nullptr, double switch_inner = 0,
                 double potential_switch = 0);
    void destroy();
    void invalidate_tail() { tail_ready_ = false; }
    [[nodiscard]] std::size_t memory_bytes() const;

  private:
    void rebuild_filtered_list(const Frame& /*f*/, const PairList& /*pairs*/);
    bool any_special_ = false;
    bool list_every_special_ = false;
    double tier_lj_[4] = {1, 1, 1, 1}, tier_coul_[4] = {1, 1, 1, 1};
    bool tail_ready_ = false;
    double etail_pref_ = 0, ptail_pref_ = 0;
    const PairList* types_source_ = nullptr;
    unsigned long long types_version_ = 0;
    /// Owner row → (partner tag, tier) CSR from kAtom_special, rebuilt with
    /// the pair list (sort / migration reorder rows). Tier 1/2/3 = 1-2/1-3/
    /// 1-4, listed nearest tier first so the first match wins.
    std::vector<int> special_off_;
    std::vector<TagInt> special_tag_;
    std::vector<std::uint8_t> special_tier_;
    int n_threads_ = 1;

    /// Parallel to PairList::neighbors[] (no compact copy): the pair's tier,
    /// 0 for an ordinary pair. One byte per pair instead of two floats.
    std::vector<std::uint8_t> pair_tier_;
    // Null source denotes an unbuilt cache; version zero is a valid list.
    const PairList* scale_source_ = nullptr;
    unsigned long long scale_version_ = 0;
    md::PairLoop loop_; ///< shared CPU pair walk (cached row partition)
};

} // namespace ATV::cpu::internal
