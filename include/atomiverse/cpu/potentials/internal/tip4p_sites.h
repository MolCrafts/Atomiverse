#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace ATV::cpu::internal
{
struct WaterTags
{
    std::vector<int> h1_;
    std::vector<int> h2_;
    std::vector<char> is_O_;
    std::uint64_t revision_ = 0;
    int n_sites_ = 0;
    // Null source denotes an unresolved cache; version zero is a valid list.
    const PairList* sites_source_ = nullptr;
    unsigned long long sites_version_ = 0;

    void resize_tags(int n)
    {
        h1_.resize(n);
        h2_.resize(n);
        is_O_.resize(n);
    }
    void resolve(const Frame& f, int n, int type_O_, int type_H_, const PairList* pairs, const char* model)
    {
        const int* type = f.span(kAtom_type).data();
        const TagInt* tag = std::as_const(f).span(kAtom_tag).data();
        const auto& index = f.meta.get(kTagIndex);
        // Resolve H partners once per neighbor build: a rebuild is the only
        // point where exchange / atom sort / borders renumber rows, and a sort
        // keeps the row count, so the count alone cannot detect it (reset when
        // the neighbor list was just rebuilt).
        if (revision_ != f.row_revision() || n_sites_ != n || h1_.empty() || sites_source_ != pairs ||
            sites_version_ != (pairs ? pairs->version : 0))
        {
            revision_ = 0;
            n_sites_ = n;
            sites_source_ = pairs;
            sites_version_ = (pairs ? pairs->version : 0);
            if (static_cast<std::size_t>(n) > h1_.size())
                throw std::runtime_error(std::string(model) + " owner count grew, rebuild the evaluator");
            std::fill_n(is_O_.begin(), n, 0);

            for (int i = 0; i < n; ++i)
            {
                if (i < f.nlocal())
                {
                    auto owner = index.find(tag[i]);
                    if (owner == index.end() || owner->second != i)
                        throw std::runtime_error(std::string(model) + " requires unique owned atom tags");
                }
                if (type[i] != type_O_)
                    continue;
                is_O_[i] = 1;
                const TagInt t = tag[i];
                if (t > std::numeric_limits<TagInt>::max() - 2)
                    throw std::runtime_error(std::string(model) + " oxygen tag must leave room for two hydrogens");
                auto it1 = index.find(t + 1);
                auto it2 = index.find(t + 2);
                if (it1 == index.end() || it2 == index.end())
                {
                    throw std::runtime_error(std::string(model) + " hydrogen missing for oxygen tag "
                                                                  "(need consecutive tags t, t+1, t+2)");
                }
                const int iH1 = it1->second;
                const int iH2 = it2->second;
                if (iH1 >= n || iH2 >= n || type[iH1] != type_H_ || type[iH2] != type_H_)
                {
                    throw std::runtime_error(std::string(model) + " hydrogen "
                                                                  "has incorrect atom type");
                }
                h1_[i] = iH1;
                h2_[i] = iH2;
            }
            revision_ = f.row_revision();
        }
    }
};

struct Tip4pSites : WaterTags
{
    std::vector<StorageReal> mx_, my_, mz_;
    std::vector<AccReal> fx, fy, fz;
    void resize_sites(int n)
    {
        resize_tags(n);
        mx_.resize(n);
        my_.resize(n);
        mz_.resize(n);
    }
    void prepare(int n)
    {
        resize_sites(n);
        fx.resize(n);
        fy.resize(n);
        fz.resize(n);
    }
    void refresh(const Frame& f, int n, int type_O_, int type_H_, double alpha_, const PairList* pairs)
    {
        resolve(f, n, type_O_, type_H_, pairs, "TIP4P");
        const StorageReal* x = f.span(kAtom_x).data();
        const StorageReal* y = f.span(kAtom_y).data();
        const StorageReal* z = f.span(kAtom_z).data();
        const auto& box = f.box;

        for (int i = 0; i < n; ++i)
        {
            if (!is_O_[i])
            {
                mx_[i] = x[i];
                my_[i] = y[i];
                mz_[i] = z[i];
                continue;
            }
            const int iH1 = h1_[i];
            const int iH2 = h2_[i];
            // Closest-image H relative to O.
            double dx1 = x[iH1] - x[i];
            double dy1 = y[iH1] - y[i];
            double dz1 = z[iH1] - z[i];
            box.min_image(dx1, dy1, dz1);
            double dx2 = x[iH2] - x[i];
            double dy2 = y[iH2] - y[i];
            double dz2 = z[iH2] - z[i];
            box.min_image(dx2, dy2, dz2);
            mx_[i] = x[i] + alpha_ * 0.5 * (dx1 + dx2);
            my_[i] = y[i] + alpha_ * 0.5 * (dy1 + dy2);
            mz_[i] = z[i] + alpha_ * 0.5 * (dz1 + dz2);
        }
    }

    void clear_forces(int n)
    {
        std::fill_n(fx.begin(), n, 0);
        std::fill_n(fy.begin(), n, 0);
        std::fill_n(fz.begin(), n, 0);
    }
    void scatter(Frame& f, int n, double alpha) const
    {
        auto x = f.span(kAtom_fx);
        auto y = f.span(kAtom_fy);
        auto z = f.span(kAtom_fz);
        auto add = [&](int i, int j, double w) {
            x[j] += w * fx[i];
            y[j] += w * fy[i];
            z[j] += w * fz[i];
        };
        for (int i = 0; i < n; ++i)
        {
            if (!is_O_[i])
            {
                add(i, i, 1);
                continue;
            }
            add(i, i, 1 - alpha);
            add(i, h1_[i], alpha / 2);
            add(i, h2_[i], alpha / 2);
        }
    }
};
} // namespace ATV::cpu::internal
