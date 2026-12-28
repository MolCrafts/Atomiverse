/// @brief Cache the bond-graph tier of every pair on each neighbor rebuild.
#include "atomiverse/cpu/potentials/internal/screened_lj_walk.h"
#include "atomiverse/cpu/neighbor/pair_list.h"

#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif
namespace ATV::cpu::internal
{
void ScreenedLJWalk::build(const BuildContext& ctx, std::array<double, 3> lj, std::array<double, 3> coul,
                           bool list_every_special)
{
    scale_source_ = nullptr;
    loop_.reset();
    n_threads_ = 1;
#ifdef _OPENMP
    n_threads_ = omp_get_max_threads();
#endif
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(n_threads_, ctx.frame.capacity());

    types_source_ = nullptr;
    tail_ready_ = false;
    list_every_special_ = list_every_special;
    any_special_ = list_every_special;
    for (int i = 0; i < 3; ++i)
    {
        tier_lj_[i + 1] = lj[i];
        tier_coul_[i + 1] = coul[i];
        any_special_ |= lj[i] != 1 || coul[i] != 1;
    }
    scale_version_ = 0;
}

void ScreenedLJWalk::rebuild_filtered_list(const Frame& f, const md::PairList& pairs)
{
    // One byte per pair, parallel to pairs.neighbors[] (no compact copy):
    // the special tier of (i, j), 0 for an ordinary pair. Rebuilt with the
    // list because atom sort and migration reorder owner rows.
    const int n = pairs.inum;
    const auto nspecial = f.span(kAtom_nspecial);
    const auto special = f.span(kAtom_special);
    const TagInt* __restrict tag = std::as_const(f).span(kAtom_tag);

    // Owner → (partner tag, tier) CSR. kAtom_special lists 1-2, then 1-3,
    // then 1-4 partners, so a ring atom seen at two tiers keeps the nearer one
    // (first match below). Tiers whose LJ and Coulomb weights are both 1 are
    // not listed unless every bonded pair is tagged.
    special_off_.assign(static_cast<std::size_t>(n) + 1, 0);
    special_tag_.clear();
    special_tier_.clear();
    for (int i = 0; i < n; ++i)
    {
        const int end[3] = {nspecial(i, 0), nspecial(i, 1), nspecial(i, 2)};
        int s = 0;
        for (int tier = 1; tier <= 3; ++tier)
        {
            for (; s < end[tier - 1]; ++s)
            {
                if (!list_every_special_ && tier_lj_[tier] == 1.0 && tier_coul_[tier] == 1.0)
                    continue;
                const TagInt tj = special(i, s);
                if (tj == tag[i])
                    continue;
                special_tag_.push_back(tj);
                special_tier_.push_back(static_cast<std::uint8_t>(tier));
            }
        }
        special_off_[static_cast<std::size_t>(i) + 1] = static_cast<int>(special_tag_.size());
    }

    pair_tier_.assign(static_cast<std::size_t>(pairs.total_pairs), 0);
    const int* __restrict numneigh = pairs.numneigh.data();
    const int* __restrict firstneigh = pairs.firstneigh.data();
    const int* __restrict neighbors = pairs.neighbors.data();
    std::uint8_t* __restrict out = pair_tier_.data();
    const int* __restrict soff = special_off_.data();
    const TagInt* __restrict stag = special_tag_.data();
    const std::uint8_t* __restrict stier = special_tier_.data();
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i)
    {
        const int s0 = soff[i];
        const int s1 = soff[i + 1];
        if (s0 == s1)
            continue; // already 0
        const int off = firstneigh[i];
        for (int jj = 0; jj < numneigh[i]; ++jj)
        {
            const TagInt tj = tag[neighbors[off + jj]];
            for (int s = s0; s < s1; ++s)
            {
                if (stag[s] == tj)
                {
                    out[off + jj] = stier[s];
                    break;
                }
            }
        }
    }
}

void ScreenedLJWalk::destroy()
{
    special_off_.clear();
    special_tag_.clear();
    special_tier_.clear();
    pair_tier_.clear();
    scale_version_ = 0;
    scale_source_ = nullptr;
    // any_special_ is configuration (set_special_bonds), not build state: a
    // destroy → build cycle must keep the exclusions.
}

std::size_t ScreenedLJWalk::memory_bytes() const
{
    std::size_t b = 0;
    b += pair_tier_.capacity();
    b += special_tag_.capacity() * sizeof(TagInt);
    return b;
}

} // namespace ATV::cpu::internal
