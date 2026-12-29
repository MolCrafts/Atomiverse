/// @file src/cpu/multiscale/internal/classical_nonbonded.cpp
#include "atomiverse/cpu/multiscale/internal/classical_nonbonded.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"

namespace ATV::cpu::multiscale::internal
{

ClassicalNonbonded::ClassicalNonbonded(const std::vector<LJTypeCoeff>& lj, double cutoff, bool with_coulomb)
    : cutoff_(cutoff), cutoff2_(cutoff * cutoff), with_coulomb_(with_coulomb)
{
    if (!(cutoff > 0.0))
        throw std::invalid_argument("ClassicalNonbonded: cutoff must be > 0");

    std::unordered_map<int, PairParam> diag;
    for (const auto& c : lj)
    {
        if (!(c.epsilon >= 0.0) || !(c.sigma > 0.0))
            throw std::invalid_argument("ClassicalNonbonded: invalid LJ coefficients");
        table_[key_(c.type_i, c.type_j)] = {c.epsilon, c.sigma};
        if (c.type_i == c.type_j)
            diag[c.type_i] = {c.epsilon, c.sigma};
    }
    for (auto it = diag.begin(); it != diag.end(); ++it)
    {
        for (auto jt = std::next(it); jt != diag.end(); ++jt)
        {
            const auto k = key_(it->first, jt->first);
            if (table_.contains(k))
                continue;
            PairParam p;
            p.eps = std::sqrt(it->second.eps * jt->second.eps);
            p.sigma = 0.5 * (it->second.sigma + jt->second.sigma);
            table_[k] = p;
        }
    }
}

ClassicalNonbonded::PairParam ClassicalNonbonded::lookup_(int ti, int tj) const
{
    auto it = table_.find(key_(ti, tj));
    if (it != table_.end())
        return it->second;
    throw std::invalid_argument("ClassicalNonbonded: missing LJ pair coefficient (supply diagonals or "
                                "an explicit pair)");
}

ClassicalNonbonded::Energies ClassicalNonbonded::launch(const LaunchContext& ctx, const std::vector<int>& model_rows,
                                                        bool forces_requested) const
{
    auto& frame = ctx.frame;
    const NearestPairs pairs(ctx, NeighborListMode::Half, cutoff_, "ONIOM low level");
    const auto type = frame.span(kAtom_type);
    const auto charge = std::as_const(frame).span(kAtom_charge);
    const double qqrd2e = ctx.runtime.units.coulomb_constant();
    AccReal* fx = nullptr;
    AccReal* fy = nullptr;
    AccReal* fz = nullptr;
    if (forces_requested)
    {
        fx = frame.span(kAtom_fx);
        fy = frame.span(kAtom_fy);
        fz = frame.span(kAtom_fz);
    }
    std::vector<char> in_model(frame.nlocal());
    for (const int i : model_rows)
        in_model[i] = 1;

    Energies total;
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const double qi = with_coulomb_ ? charge[i] : 0.0;
        pairs.for_each(i, [&](int j, double dx, double dy, double dz, double r2) {
            if (r2 >= cutoff2_)
                return;
            const PairParam p = lookup_(type[i], type[j]);
            const bool coulomb = qi != 0.0 && charge[j] != 0.0;
            if (p.eps == 0.0 && !coulomb)
                return;
            if (r2 == 0.0)
            {
                throw std::invalid_argument("ClassicalNonbonded: coincident interacting sites at rows " +
                                            std::to_string(std::min(i, j)) + " and " + std::to_string(std::max(i, j)));
            }

            double e = 0.0;
            double fpair = 0.0;
            if (p.eps > 0.0)
            {
                const double r2inv = 1.0 / r2;
                const double sig2 = p.sigma * p.sigma;
                const double s2 = sig2 * r2inv;
                const double s6 = s2 * s2 * s2;
                const double s2c = sig2 / cutoff2_;
                const double s6c = s2c * s2c * s2c;
                const double vshift = 4.0 * p.eps * (s6c * s6c - s6c);
                e += 4.0 * p.eps * (s6 * s6 - s6) - vshift;
                fpair += 24.0 * p.eps * r2inv * (2.0 * s6 * s6 - s6);
            }
            if (coulomb)
            {
                const double r = std::sqrt(r2);
                const double qq = qqrd2e * qi * charge[j];
                e += qq / r;
                fpair += qq / (r2 * r);
            }
            total.real += e;
            if (in_model[i] && in_model[j])
            {
                // The forces of the two sums cancel.
                total.model += e;
                return;
            }
            if (fx)
            {
                fx[i] += fpair * dx;
                fy[i] += fpair * dy;
                fz[i] += fpair * dz;
                fx[j] -= fpair * dx;
                fy[j] -= fpair * dy;
                fz[j] -= fpair * dz;
            }
        });
    }
    return total;
}

} // namespace ATV::cpu::multiscale::internal
