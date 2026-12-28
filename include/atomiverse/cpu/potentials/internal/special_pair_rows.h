/// @brief Cached special-bond filtering for cutoff pair styles.
#pragma once

#include <algorithm>
#include <array>
#include <vector>

#include "atomiverse/cpu/potentials/pair_loop.h"

namespace ATV::cpu::internal {

class SpecialPairRows {
    // Owner rows already follow atom sorting and migration in the Frame.
    // Bind fresh spans on refresh instead of copying topology by tag.
    struct Topology {
        const TagInt* tags;
        Span<const int> counts;
        Span<const TagInt> partners;
        std::array<double, 3> weights;

        double scale(int i, int j) const {
            const TagInt tag = tags[j];
            if (tag == tags[i])
                return 1;
            for (int k = 0; k < counts(i, 2); ++k) {
                if (partners(i, k) == tag) {
                    const int tier = (k >= counts(i, 0)) + (k >= counts(i, 1));
                    if (weights[tier] != 1)
                        return weights[tier];
                }
            }
            return 1;
        }
    };

  public:
    Topology topology(const Frame& f) const {
        return {f.span(kAtom_tag), f.span(kAtom_nspecial),
                f.span(kAtom_special), weights_};
    }

    // The neighbor provider has no fixed upper bound. For a list larger
    // than the cache, apply weights to survivors in PairLoop directly.
    template <class Kernel>
    struct Direct {
        const Kernel& kernel;
        Topology topology;
        double cutoff_sq() const { return kernel.cutoff_sq(); }
        int row(int i) const { return i; }
        bool singular_at_zero(int i, int j) const
            requires requires { kernel.singular_at_zero(i, j); }
        {
            return topology.scale(i, j) != 0 && kernel.singular_at_zero(i, j);
        }
        md::PairTerm operator()(int i, const md::PairSite& p,
                                const md::PairChunk&) const {
            const double sc = topology.scale(i, p.j);
            if (sc == 0)
                return {};
            return kernel.term(kernel.row(i), p.j, sc, p.r2);
        }
    };

    void build(const Frame& frame, double s12, double s13, double s14) {
        source_ = nullptr;
        weights_ = {s12, s13, s14};
        active_ = s12 != 1 || s13 != 1 || s14 != 1;
        fractional_ = false;
        if (!active_)
            return;
        const auto owners = static_cast<std::size_t>(frame.capacity());
        numneigh_.resize(owners);
        firstneigh_.resize(owners);
        // Reserve one survivor chunk per owner. Only written entries are resident.
        const auto slots = owners * md::kPairChunk;
        neighbors_.reserve(slots);
        for (double weight : weights_)
            if (weight != 0 && weight != 1) {
                fractional_ = true;
                scale_.reserve(slots);
                break;
            }
    }

    // A list rebuild can introduce fractional survivors even when the
    // current list needs no scale array. Keep the row layout stable.
    bool has_fractional_weights() const { return fractional_; }

    struct View {
        md::PairRows rows;
        const double* scales;
        bool direct;
    };

    // Keep the source identity and version for PairLoop's row partition.
    // A null scale pointer selects the unit-weight SIMD walk.
    View rows(const Frame& frame, const md::PairList& pairs) {
        auto view = md::PairRows::of(pairs);
        if (!active_)
            return {view, nullptr, false};
        if (static_cast<std::size_t>(frame.nlocal()) > numneigh_.size()
            || pairs.neighbors.size() > numneigh_.size() * md::kPairChunk)
            return {view, nullptr, true};
        if (source_ != &pairs || version_ != pairs.version) {
            rebuild(frame, pairs);
            source_ = &pairs;
            version_ = pairs.version;
        }
        view.numneigh = numneigh_.data();
        view.firstneigh = firstneigh_.data();
        view.neighbors = neighbors_.data();
        return {view, scale_.empty() ? nullptr : scale_.data(), false};
    }

    std::size_t memory_bytes() const {
        return (neighbors_.size() + numneigh_.size() + firstneigh_.size())
                   * sizeof(int)
               + scale_.size() * sizeof(double);
    }

  private:
    void rebuild(const Frame& f, const md::PairList& pairs) {
        const auto owners = topology(f);
        neighbors_.clear();
        scale_.clear();
        // A prefix of excluded tiers needs only a tag membership test.
        int excluded = 0;
        while (excluded < 3 && weights_[excluded] == 0)
            ++excluded;
        const bool prefix =
            excluded > 0
            && std::all_of(weights_.begin() + excluded, weights_.end(),
                           [](double weight) { return weight == 1; });
        for (int ii = 0; ii < pairs.inum; ++ii) {
            const int i = pairs.ilist[ii];
            const int off = pairs.firstneigh[i];
            const int jn = pairs.numneigh[i];
            firstneigh_[i] = static_cast<int>(neighbors_.size());
            if (prefix) {
                const int count = owners.counts(i, excluded - 1);
                for (int jj = 0; jj < jn; ++jj) {
                    const int j = pairs.neighbors[off + jj];
                    const auto tag = owners.tags[j];
                    int k = 0;
                    while (k < count && owners.partners(i, k) != tag)
                        ++k;
                    if (k == count || tag == owners.tags[i])
                        neighbors_.push_back(j);
                }
            } else
                for (int jj = 0; jj < jn; ++jj) {
                    const int j = pairs.neighbors[off + jj];
                    const double sc = owners.scale(i, j);
                    if (sc == 0.0)
                        continue;
                    // Materialize the reserved weights only for a non-unit survivor.
                    if (sc != 1.0 && scale_.empty())
                        scale_.resize(neighbors_.size(), 1.0);
                    if (sc != 1.0 || !scale_.empty())
                        scale_.push_back(sc);
                    neighbors_.push_back(j);
                }
            numneigh_[i] = static_cast<int>(neighbors_.size()) - firstneigh_[i];
        }
    }

    std::array<double, 3> weights_{};
    bool active_ = false;
    bool fractional_ = false;
    std::vector<int> neighbors_, numneigh_, firstneigh_;
    std::vector<double> scale_;
    const md::PairList* source_ = nullptr;
    unsigned long long version_ = 0;
};

} // namespace ATV::cpu::internal
