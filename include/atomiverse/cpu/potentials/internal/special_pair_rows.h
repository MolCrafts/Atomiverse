/// @brief Cached special-bond filtering for cutoff pair styles.
#pragma once

#include "atomiverse/cpu/potentials/pair_loop.h"
#include "atomiverse/cpu/potentials/special_scale.h"

namespace ATV::cpu::internal {

class SpecialPairRows {
  public:
    void build(const Frame& frame, double s12, double s13, double s14) {
        source_ = nullptr;
        special_.s12 = s12;
        special_.s13 = s13;
        special_.s14 = s14;
        special_.rebuild(frame, frame.nlocal());
    }

    // Keep the source identity and version for PairLoop's row partition.
    // A null scale pointer selects the unit-weight SIMD walk.
    std::pair<md::PairRows, const double*> rows(const Frame& frame,
                                                const md::PairList& pairs) {
        auto view = md::PairRows::of(pairs);
        if (!special_.active())
            return {view, nullptr};
        if (source_ != &pairs || version_ != pairs.version) {
            rebuild(frame, pairs);
            source_ = &pairs;
            version_ = pairs.version;
        }
        view.numneigh = numneigh_.data();
        view.firstneigh = firstneigh_.data();
        view.neighbors = neighbors_.data();
        return {view, scale_.empty() ? nullptr : scale_.data()};
    }

    std::size_t memory_bytes() const {
        // `size()` (live elements) ≈ resident pages — see PairList::bytes.
        std::size_t n = 0;
        n += (neighbors_.size() + numneigh_.size() + firstneigh_.size())
             * sizeof(int);
        n += scale_.size() * sizeof(double);
        for (const auto& list : special_.by_owner)
            n += list.capacity() * sizeof(std::pair<std::int64_t, double>);
        n += special_.tag_to_owner.size()
             * (sizeof(std::int64_t) + sizeof(int) + 16);
        return n;
    }

  private:
    // Re-read owner tags after migration, even when the list object is reused.
    void rebuild(const Frame& f, const md::PairList& pairs) {
        special_.rebuild(f, f.nlocal());

        numneigh_.assign(f.n_total(), 0);
        firstneigh_.assign(f.n_total(), 0);
        neighbors_.clear();
        scale_.clear();
        neighbors_.reserve(pairs.total_pairs);
        const int* numneigh = pairs.numneigh.data();
        const int* firstneigh = pairs.firstneigh.data();
        const int* neighbors = pairs.neighbors.data();
        const TagInt* __restrict tag = f.span(kAtom_tag);

        for (int ii = 0; ii < pairs.inum; ++ii) {
            const int i = pairs.ilist[ii];
            const int off = firstneigh[i];
            const int jn = numneigh[i];
            firstneigh_[i] = static_cast<int>(neighbors_.size());
            int kept = 0;
            for (int jj = 0; jj < jn; ++jj) {
                const int j = neighbors[off + jj];
                const double sc = special_.scale_owner(i, tag[j]);
                if (sc == 0.0)
                    continue;
                // Exclusions alone leave unit weights. Materialize the parallel
                // array only at the first non-unit survivor, including its prefix.
                if (sc != 1.0 && scale_.empty()) {
                    scale_.reserve(pairs.total_pairs);
                    scale_.resize(neighbors_.size(), 1.0);
                }
                if (sc != 1.0 || !scale_.empty())
                    scale_.push_back(sc);
                neighbors_.push_back(j);
                ++kept;
            }
            numneigh_[i] = kept;
        }
    }

    md::SpecialScaleTable special_;
    std::vector<int> neighbors_, numneigh_, firstneigh_;
    std::vector<double> scale_;
    const md::PairList* source_ = nullptr;
    unsigned long long version_ = 0;
};

} // namespace ATV::cpu::internal
