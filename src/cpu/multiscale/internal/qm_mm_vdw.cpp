/// @file src/cpu/multiscale/internal/qm_mm_vdw.cpp
#include "atomiverse/cpu/multiscale/internal/qm_mm_vdw.h"

#include <cmath>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{
// Many MM forces can cancel on one QM site. Neumaier summation
// retains the low bits lost before the opposite terms arrive.
struct ForceSum
{
    double sum = 0, correction = 0;
    void add(double term)
    {
        const double next = sum + term;
        correction += std::abs(sum) >= std::abs(term) ? (sum - next) + term : (term - next) + sum;
        sum = next;
    }
    [[nodiscard]] double value() const { return sum + correction; }
};

[[noreturn]] void report_coincident(int iq, int j)
{
    throw std::invalid_argument("QmMmVdw: coincident interacting sites at QM row " + std::to_string(iq) +
                                " and MM row " + std::to_string(j));
}
} // namespace

QmMmVdw::QmMmVdw(const std::vector<LJTypeCoeff>& cross_lj, double cutoff) : cutoff_(cutoff), cutoff2_(cutoff * cutoff)
{
    if (!(cutoff > 0.0))
        throw std::invalid_argument("QmMmVdw: cutoff must be > 0");

    // Seed table from explicit rows.
    std::unordered_map<int, LJTypeCoeff> diag;
    for (const auto& c : cross_lj)
    {
        if (!(c.epsilon >= 0.0) || !(c.sigma > 0.0))
            throw std::invalid_argument("QmMmVdw: invalid LJ coefficients");
        table_[key_(c.type_i, c.type_j)] = {c.epsilon, c.sigma * c.sigma};
        if (c.type_i == c.type_j)
            diag[c.type_i] = c;
    }
    // Lorentz–Berthelot fill for missing off-diagonals among known diagonals.
    for (auto it = diag.begin(); it != diag.end(); ++it)
    {
        for (auto jt = std::next(it); jt != diag.end(); ++jt)
        {
            const auto k = key_(it->first, jt->first);
            if (table_.contains(k))
                continue;
            PairParam p;
            p.eps = std::sqrt(it->second.epsilon * jt->second.epsilon);
            const double sigma = 0.5 * (it->second.sigma + jt->second.sigma);
            p.sigma2 = sigma * sigma;
            table_[k] = p;
        }
    }
    for (auto& [key, p] : table_)
    {
        const double ratio = p.sigma2 / cutoff2_;
        const double c = ratio * ratio * ratio;
        p.shift = 4 * p.eps * (c * c - c);
    }
}

QmMmVdw::PairParam QmMmVdw::lookup_(int ti, int tj) const
{
    auto it = table_.find(key_(ti, tj));
    if (it != table_.end())
        return it->second;
    return {}; // ε=0 → no interaction
}

double QmMmVdw::launch(const LaunchContext& ctx, const std::vector<int>& qm_rows, bool forces_requested) const
{
    if (table_.empty())
        return 0;
    return cross(ctx, qm_rows, forces_requested, 0).first;
}

std::pair<double, double> QmMmVdw::cross(const LaunchContext& ctx, const std::vector<int>& qm_rows,
                                         bool forces_requested, double coulomb) const
{
    auto& frame = ctx.frame;
    if (qm_rows.empty())
        return {};
    // Full rows hold every MM partner of a QM atom, so no other row is read.
    const NearestPairs pairs(ctx, NeighborListMode::Full, cutoff_, "QM/MM coupling");

    const auto type = frame.span(kAtom_type);
    AccReal* fx = nullptr;
    AccReal* fy = nullptr;
    AccReal* fz = nullptr;
    if (forces_requested)
    {
        fx = frame.span(kAtom_fx);
        fy = frame.span(kAtom_fy);
        fz = frame.span(kAtom_fz);
    }

    const StorageReal* charge = coulomb == 0 ? nullptr : std::as_const(frame).span(kAtom_charge).data();
    std::vector<char> is_qm(frame.nlocal());
    for (const int iq : qm_rows)
        is_qm[iq] = 1;
    double lj = 0;
    double electrostatic = 0;
    for (const int iq : qm_rows)
    {
        const int ti = type[iq];
        const double qi = charge ? coulomb * charge[iq] : 0;
        ForceSum qx;
        ForceSum qy;
        ForceSum qz;
        pairs.for_each(iq, [&](int j, double dx, double dy, double dz, double r2) {
            if (is_qm[j] || r2 >= cutoff2_)
                return;
            const auto p = lookup_(ti, type[j]);
            if (r2 == 0.0)
            {
                if (p.eps != 0 || (qi != 0 && charge[j] != 0))
                    report_coincident(iq, j);
                return;
            }
            const double inv2 = 1 / r2;
            const double s2 = (p.eps != 0.0) ? p.sigma2 * inv2 : 0;
            const double s = s2 * s2 * s2;
            const double ec = (qi != 0.0) ? qi * charge[j] * std::sqrt(inv2) : 0;
            electrostatic += ec;
            lj += 4 * p.eps * (s * s - s) - p.shift;
            if (fx)
            {
                const double f = (24 * p.eps * (2 * s * s - s) + ec) * inv2;
                // Round once so both atoms receive opposite pair forces.
                const double px = std::fma(f, dx, 0.0);
                const double py = std::fma(f, dy, 0.0);
                const double pz = std::fma(f, dz, 0.0);
                qx.add(px);
                fx[j] -= px;
                qy.add(py);
                fy[j] -= py;
                qz.add(pz);
                fz[j] -= pz;
            }
        });
        if (fx)
        {
            fx[iq] += qx.value();
            fy[iq] += qy.value();
            fz[iq] += qz.value();
        }
    }
    return {lj, electrostatic};
}

} // namespace ATV::cpu::multiscale::internal
