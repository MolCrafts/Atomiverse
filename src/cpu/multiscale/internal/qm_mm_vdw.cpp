/// @file src/cpu/multiscale/internal/qm_mm_vdw.cpp
#include "atomiverse/cpu/multiscale/internal/qm_mm_vdw.h"

#include <cmath>
#include <iterator>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV {
namespace cpu {
namespace multiscale {
namespace internal {

QmMmVdw::QmMmVdw(std::vector<LJTypeCoeff> cross_lj, double cutoff)
    : cutoff_(cutoff), cutoff2_(cutoff * cutoff) {
    if (!(cutoff > 0.0))
        throw std::invalid_argument("QmMmVdw: cutoff must be > 0");

    // Seed table from explicit rows.
    std::unordered_map<int, LJTypeCoeff> diag;
    for (const auto& c : cross_lj) {
        if (!(c.epsilon >= 0.0) || !(c.sigma > 0.0))
            throw std::invalid_argument("QmMmVdw: invalid LJ coefficients");
        table_[key_(c.type_i, c.type_j)] = {c.epsilon, c.sigma * c.sigma};
        if (c.type_i == c.type_j)
            diag[c.type_i] = c;
    }
    // Lorentz–Berthelot fill for missing off-diagonals among known diagonals.
    for (auto it = diag.begin(); it != diag.end(); ++it) {
        for (auto jt = std::next(it); jt != diag.end(); ++jt) {
            const auto k = key_(it->first, jt->first);
            if (table_.count(k))
                continue;
            PairParam p;
            p.eps = std::sqrt(it->second.epsilon * jt->second.epsilon);
            const double sigma = 0.5 * (it->second.sigma + jt->second.sigma);
            p.sigma2 = sigma * sigma;
            table_[k] = p;
        }
    }
    for (auto& [key, p] : table_) {
        const double ratio = p.sigma2 / cutoff2_;
        const double c = ratio * ratio * ratio;
        p.shift = 4 * p.eps * (c * c - c);
    }
}

QmMmVdw::PairParam QmMmVdw::lookup_(int ti, int tj) const {
    auto it = table_.find(key_(ti, tj));
    if (it != table_.end())
        return it->second;
    return {}; // ε=0 → no interaction
}

double QmMmVdw::launch(Frame& frame, const std::vector<int>& qm_rows,
                       bool forces_requested) const {
    if (table_.empty())
        return 0;
    return cross(frame, qm_rows, forces_requested, 0).first;
}

std::pair<double, double> QmMmVdw::cross(Frame& frame,
                                         const std::vector<int>& qm_rows,
                                         bool forces_requested, double coulomb,
                                         bool stress_requested) const {
    const int n = static_cast<int>(frame.nlocal());
    if (qm_rows.empty() || n == 0)
        return {};

    const auto type = frame.span(kAtom_type);
    const StorageReal* x = frame.span(kAtom_x);
    const StorageReal* y = frame.span(kAtom_y);
    const StorageReal* z = frame.span(kAtom_z);
    AccReal* fx = nullptr;
    AccReal* fy = nullptr;
    AccReal* fz = nullptr;
    if (forces_requested) {
        fx = frame.span(kAtom_fx);
        fy = frame.span(kAtom_fy);
        fz = frame.span(kAtom_fz);
    }

    const StorageReal* charge =
        coulomb == 0 ? nullptr : frame.span(kAtom_charge).data();
    const bool image = !frame.box.is_orthorhombic() || frame.box.length(0) > 0
                       || frame.box.length(1) > 0 || frame.box.length(2) > 0;
    md::Voigt6 moment;
    double lj = 0, electrostatic = 0;
    for (int iq : qm_rows) {
        const int ti = type[iq];
        const auto xi = x[iq], yi = y[iq], zi = z[iq];
        const double qi = charge ? coulomb * charge[iq] : 0;
        // Many MM forces can cancel on one QM site. Neumaier summation
        // retains the low bits lost before the opposite terms arrive.
        struct ForceSum {
            double sum = 0, correction = 0;
            void add(double term) {
                const double next = sum + term;
                correction += std::abs(sum) >= std::abs(term)
                                  ? (sum - next) + term
                                  : (term - next) + sum;
                sum = next;
            }
            double value() const { return sum + correction; }
        } qx, qy, qz;
        // Visit contiguous MM intervals between successive QM rows.
        int j = 0;
        for (std::size_t k = 0; k <= qm_rows.size(); ++k) {
            const int end = k < qm_rows.size() ? qm_rows[k] : n;
            for (; j < end; ++j) {
                double dx = x[j] - xi;
                // In free space an axial separation alone can rule out a pair
                // before fetching the other coordinates.
                if (!image && dx * dx >= cutoff2_)
                    continue;
                double dy = y[j] - yi;
                double dz = z[j] - zi;
                if (image)
                    frame.box.min_image(dx, dy, dz);
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 >= cutoff2_)
                    continue;
                const auto p = lookup_(ti, type[j]);
                if (r2 == 0.0) {
                    if (p.eps != 0 || (qi != 0 && charge[j] != 0))
                        throw std::invalid_argument(
                            "QmMmVdw: coincident interacting sites at QM row "
                            + std::to_string(iq) + " and MM row "
                            + std::to_string(j));
                    continue;
                }
                const double inv2 = 1 / r2;
                const double s2 = p.eps ? p.sigma2 * inv2 : 0;
                const double s = s2 * s2 * s2;
                const double ec = qi ? qi * charge[j] * std::sqrt(inv2) : 0;
                electrostatic += ec;
                lj += 4 * p.eps * (s * s - s) - p.shift;
                if (fx || stress_requested) {
                    const double f = (24 * p.eps * (2 * s * s - s) + ec) * inv2;
                    // Round once so both atoms receive opposite pair forces.
                    const double px = std::fma(f, dx, 0.0);
                    const double py = std::fma(f, dy, 0.0);
                    const double pz = std::fma(f, dz, 0.0);
                    if (stress_requested)
                        moment.add_pair(dx, dy, dz, px, py, pz);
                    if (!fx)
                        continue;
                    qx.add(-px);
                    fx[j] += px;
                    qy.add(-py);
                    fy[j] += py;
                    qz.add(-pz);
                    fz[j] += pz;
                }
            }
            ++j;
        }
        if (fx) {
            fx[iq] += qx.value();
            fy[iq] += qy.value();
            fz[iq] += qz.value();
        }
    }
    if (stress_requested)
        moment.flush_to(frame.meta.get(kStress));
    return {lj, electrostatic};
}

} // namespace internal
} // namespace multiscale
} // namespace cpu
} // namespace ATV
