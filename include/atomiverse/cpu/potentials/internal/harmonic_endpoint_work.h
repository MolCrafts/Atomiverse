#pragma once

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/task/task_spec.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace ATV::cpu::internal
{

/// Energy-only reduction for one fixed-topology bidirectional work iterator.
class HarmonicEndpointWork
{
    struct BondRows
    {
        int i, j, type;
    };
    std::vector<BondRows> bonds_;
    int highest_ = -1;

  public:
    std::array<double, 2> run(const Frame& frame, const std::vector<task::BondHarmonicParams>& a,
                              const std::vector<task::BondHarmonicParams>& b)
    {
        if (!frame.has_bonded())
            return {};
        if (bonds_.empty())
        {
            const auto& rows = frame.meta.get(kTagIndex);
            const auto counts = frame.span(kAtom_num_bond);
            const auto partners = frame.span(kAtom_bond_atom);
            const auto types = frame.span(kAtom_bond_type);
            for (int i = 0; i < frame.nlocal(); ++i)
            {
                for (int m = 0; m < counts[i]; ++m)
                {
                    const int type = types(i, m);
                    if (type < 0)
                        throw std::invalid_argument("negative harmonic bond type");
                    highest_ = std::max(highest_, type);
                    bonds_.push_back({i, rows.at(partners(i, m)), type});
                }
            }
        }
        if (bonds_.empty())
            return {};
        for (const auto* endpoint : {&a, &b})
        {
            for (const auto& p : *endpoint)
            {
                if (p.K.size() <= static_cast<size_t>(highest_) || p.K.size() != p.r0.size())
                    throw std::invalid_argument("BondHarmonic needs K and r0 for every raw bond type");
            }
        }

        const auto* x = frame.span(kAtom_x).data();
        const auto* y = frame.span(kAtom_y).data();
        const auto* z = frame.span(kAtom_z).data();
        double ua = 0;
        double ub = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : ua, ub)
#endif
        for (auto [i, j, type] : bonds_)
        {
            double dx = x[i] - x[j];
            double dy = y[i] - y[j];
            double dz = z[i] - z[j];
            frame.box.min_image(dx, dy, dz);
            const double rr = dx * dx + dy * dy + dz * dz;
            double r = -1;
            const auto energy = [&](const auto& terms) {
                double sum = 0;
                for (const auto& p : terms)
                {
                    const double rest = p.r0[type];
                    if (rest == 0)
                    {
                        sum += p.K[type] * rr;
                    }
                    else
                    {
                        if (r < 0)
                            r = std::sqrt(rr);
                        const double dr = r - rest;
                        sum += p.K[type] * dr * dr;
                    }
                }
                return sum;
            };
            ua += energy(a);
            ub += energy(b);
        }
        return {ua, ub};
    }
};
} // namespace ATV::cpu::internal
