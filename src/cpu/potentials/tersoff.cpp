/// @file cpu/potentials/tersoff.cpp
/// @brief Full-list traversal and Newton accumulation ported from LAMMPS
/// src/OPENMP/pair_tersoff_omp.cpp (e8c4c278a8, Axel Kohlmeyer) and
/// src/MANYBODY/pair_tersoff.cpp (stable_22Jul2025).
/// Copyright (2003) Sandia Corporation. Under the terms of Contract
/// DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
/// certain rights in this software. Distributed under the GNU General
/// Public License (GPL-2.0-only).
#include "atomiverse/cpu/potentials/tersoff.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string_view>

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV::cpu {

Tersoff::Tersoff(const std::string& text,
                 const std::map<int, std::string>& mapping, double shift)
    : count_(0), shift_(shift) {
    index_.fill(-1);
    std::map<std::string, int> labels;
    for (const auto& [z, label] : mapping) {
        if (z < 1 || z >= int(index_.size()) || label.empty()
            || !labels.emplace(label, count_).second)
            throw std::invalid_argument(
                "Tersoff: map atomic numbers 1..118 to distinct labels");
        index_[z] = count_++;
    }
    if (!count_ || !std::isfinite(shift))
        throw std::invalid_argument(
            "Tersoff: supply species and a finite shift in angstrom");
    table_.resize(count_ * count_ * count_);
    std::istringstream lines(text);
    std::stringstream records;
    std::string line, i, j, k;
    while (std::getline(lines, line)) {
        const auto comment = line.find('#');
        if (comment != std::string::npos) {
            std::istringstream header(line.substr(comment + 1));
            std::string token;
            while (header >> token)
                if (token == "UNITS:"
                    && (!(header >> token) || token != "metal"))
                    throw std::invalid_argument(
                        "Tersoff: supply a metal parameter file (UNITS: metal, "
                        "eV and angstrom)");
            line.resize(comment);
        }
        records << line << '\n';
    }
    while (records >> i) {
        double a[14];
        if (!(records >> j >> k))
            throw std::invalid_argument("Tersoff: expected three labels");
        for (double& value : a)
            if (!(records >> value) || !std::isfinite(value))
                throw std::invalid_argument(
                    "Tersoff: expected 14 finite values per triple");
        if (!labels.contains(i) || !labels.contains(j) || !labels.contains(k))
            continue;
        auto& p = table_[(labels.at(i) * count_ + labels.at(j)) * count_
                         + labels.at(k)];
        if (p.cut)
            throw std::invalid_argument("Tersoff: duplicate triple " + i + " "
                                        + j + " " + k);
        auto [m, gamma, l3, c, d, h, n, beta, l2, B, R, D, l1, A] = a;
        if ((m != 1 && m != 3) || gamma < 0 || c < 0 || d <= 0 || n < 0
            || (j == k && n == 0) || beta < 0 || l2 < 0 || B < 0 || D <= 0
            || R < D || l1 < 0 || A < 0)
            throw std::invalid_argument("Tersoff: invalid parameters for " + i
                                        + " " + j + " " + k);
        p = {m,
             gamma,
             l3,
             c * c,
             d * d,
             h,
             n,
             beta,
             l2,
             B,
             R,
             D,
             l1,
             A,
             R + D,
             std::numbers::pi / (2 * D),
             1 + c * c / (d * d),
             0,
             0};
        if (j == k) {
            p.high = std::pow(2 * n * 1e-16, -1 / n);
            p.low = std::pow(2 * n * 1e-8, -1 / n);
        }
        cutoff_ = std::max(cutoff_, p.cut - shift);
    }
    for (const auto& p : table_)
        if (!p.cut)
            throw std::invalid_argument(
                "Tersoff: provide each ordered species triple exactly once");
    if (!(cutoff_ > 0 && std::isfinite(cutoff_)))
        throw std::invalid_argument(
            "Tersoff: shift must leave a finite positive range");
}

template <bool Derivatives>
std::pair<double, double> Tersoff::Triple::cutoff(double r) const {
    if (r <= R - D)
        return {1, 0};
    const double phase = width * (r - R);
    return {0.5 * (1 - std::sin(phase)),
            Derivatives ? -0.5 * width * std::cos(phase) : 0};
}

// LAMMPS ters_bij and ters_bij_d use matched expansions at both tails.
template <bool Derivatives>
std::pair<double, double> Tersoff::Triple::order(double zeta) const {
    const double x = beta * zeta;
    if (x == 0 || x < 1 / high)
        return {1, 0};
    if (x > low) {
        const double root = 1 / std::sqrt(x);
        const double correction = x > high ? 0 : std::pow(x, -n);
        return {root * (1 - correction / (2 * n)),
                Derivatives
                    ? -0.5 * root * (1 - (1 + 1 / (2 * n)) * correction) / zeta
                    : 0};
    }
    const double power = std::pow(x, n);
    if (x < 1 / low)
        return {1 - power / (2 * n), Derivatives ? -0.5 * power / zeta : 0};
    const double b = std::pow(1 + power, -1 / (2 * n));
    return {b, Derivatives ? -0.5 * b * power / ((1 + power) * zeta) : 0};
}

void Tersoff::build(const BuildContext& ctx) {
    if (std::string_view(ctx.runtime.units.name()) != "metal")
        throw std::invalid_argument("Tersoff: set units to metal");
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(threads, ctx.frame.capacity());
}

void Tersoff::launch(const LaunchContext& ctx) {
    const auto& f = ctx.frame;
    if (!ctx.runtime.md.full_pair_list)
        throw std::runtime_error("Tersoff: install a full neighbor list");
    if (!f.has("atoms", kAtom_atomic_number.key))
        throw std::invalid_argument("Tersoff: set atomic_number on every atom");
    const auto species = f.span(kAtom_atomic_number);
    for (int i = 0; i < f.n_total(); ++i) {
        const int z = species[i];
        if (z <= 0 || z >= int(index_.size()) || index_[z] < 0)
            throw std::invalid_argument(
                "Tersoff: map every Frame atomic_number to a file label");
    }
    if (ctx.forces_requested) {
        if (ctx.stress_requested)
            evaluate<true, true>(ctx);
        else
            evaluate<true, false>(ctx);
    } else if (ctx.stress_requested)
        evaluate<false, true>(ctx);
    else
        evaluate<false, false>(ctx);
}

template <bool Forces, bool Stress>
void Tersoff::evaluate(const LaunchContext& ctx) const {
    constexpr bool derivatives = Forces || Stress;
    auto& f = ctx.frame;
    const auto& pl = *ctx.runtime.md.full_pair_list;
    const auto *x = f.span(kAtom_x).data(), *y = f.span(kAtom_y).data(),
               *z = f.span(kAtom_z).data();
    const auto* tag = f.span(kAtom_tag).data();
    const auto* species = f.span(kAtom_atomic_number).data();
    const double range2 = cutoff_ * cutoff_;
    struct Leg {
        int atom, type;
        Vec3 delta, u;
        double r, inv;
    };
    struct Gradient {
        double radial_j, radial_k, angular;
    };
    std::atomic<bool> invalid_distance{false};
    md::ForcePass pass(ctx);
    pass.for_each_chunk(pl.inum, [&](int chunk, int begin, int end,
                                     md::ForceRows rows) {
        double energy = 0;
        md::Voigt6 vir;
        constexpr int batch = 64;
        Leg first[batch];
        Gradient cache[batch];
        for (int ii = begin; ii < end; ++ii) {
            const int i = pl.ilist[ii], nn = pl.numneigh[i];
            const auto* center =
                table_.data() + index_[species[i]] * count_ * count_;
            Vec3 fi = Vec3::zeros();
            auto next_leg = [&](int& cursor, Leg& leg) {
                while (cursor < nn) {
                    const int j = pl.neighbors[pl.firstneigh[i] + cursor++];
                    const Vec3 d{x[j] - x[i], y[j] - y[i], z[j] - z[i]};
                    const double sq = d.norm_squared();
                    if (sq >= range2)
                        continue;
                    const double r = std::sqrt(sq);
                    if (r == 0 || r + shift_ <= 0) {
                        invalid_distance.store(true, std::memory_order_relaxed);
                        continue;
                    }
                    leg = {j,           index_[species[j]], d,
                           d * (1 / r), r + shift_,         1 / r};
                    return true;
                }
                return false;
            };
            auto scatter = [&](const Leg& leg, const Vec3& force) {
                if constexpr (Forces) {
                    rows.fx[leg.atom] += force.x();
                    rows.fy[leg.atom] += force.y();
                    rows.fz[leg.atom] += force.z();
                    fi = fi - force;
                }
                if constexpr (Stress)
                    vir.add_pair(leg.delta.x(), leg.delta.y(), leg.delta.z(),
                                 force.x(), force.y(), force.z());
            };
            int cursor = 0;
            int size = 0;
            while (size < batch && next_leg(cursor, first[size]))
                ++size;
            // Keep the first short row resident. For unusually long rows,
            // replay the tail for each directed bond, using bounded storage.
            auto bond = [&](const Leg& a) {
                const int j = a.atom;
                const auto* triples = center + a.type * count_;
                const Triple& p = triples[a.type];
                if (a.r >= p.cut)
                    return;
                const auto [fc, df] = p.cutoff<derivatives>(a.r);
                const auto& d = a.delta;
                const bool odd = (tag[i] ^ tag[j]) & 1;
                const bool owner =
                    tag[i] == tag[j]
                        ? (d.z() > 0
                           || (d.z() == 0
                               && (d.y() > 0 || (d.y() == 0 && d.x() > 0))))
                        : (tag[i] > tag[j]) == odd;
                double radial = 0;
                if (owner) {
                    const double rep = p.A * std::exp(-p.lambda1 * a.r);
                    energy += fc * rep;
                    if constexpr (derivatives)
                        radial = rep * (p.lambda1 * fc - df);
                }
                double zeta = 0;
                // Resolve dq/da and dq/db in the two unit-vector directions.
                // The cross coefficient is shared before division by each physical length.
                auto environment = [&](const Leg& b, Gradient& grad) {
                    const Triple& t = triples[b.type];
                    if (b.atom == j || b.r >= t.cut) {
                        grad = {};
                        return 0.0;
                    }
                    const auto [fk, dfk] = t.cutoff<derivatives>(b.r);
                    const double cosine = a.u.dot(b.u), h = t.h - cosine;
                    const double denom = t.d2 + h * h;
                    const double ratio = t.c2 / denom;
                    const double g = t.gamma * (t.angular - ratio);
                    double e = 1, L = 0;
                    if (t.lambda3 != 0) {
                        const double w = t.lambda3 * (a.r - b.r);
                        const double arg = t.m == 3 ? w * w * w : w;
                        e = arg > 69.0776    ? 1e30
                            : arg < -69.0776 ? 0
                                             : std::exp(arg);
                        L = t.m == 3 ? 3 * t.lambda3 * w * w : t.lambda3;
                    }
                    const double q = fk * g * e;
                    if constexpr (derivatives) {
                        const double angular =
                            -2 * t.gamma * ratio * h / denom * fk * e;
                        grad = {q * L - angular * cosine * a.inv,
                                dfk * g * e - q * L - angular * cosine * b.inv,
                                angular};
                    }
                    return q;
                };
                for (int k = 0; k < size; ++k)
                    zeta += environment(first[k], cache[k]);
                int tail = cursor;
                Leg b;
                Gradient grad;
                while (next_leg(tail, b))
                    zeta += environment(b, grad);
                const auto [bij, slope] = p.order<derivatives>(zeta);
                const double attr = -0.5 * p.B * std::exp(-p.lambda2 * a.r);
                energy += fc * attr * bij;
                if constexpr (derivatives) {
                    radial += attr * bij * (p.lambda2 * fc - df);
                    Vec3 fj = a.u * radial;
                    const double scale = -attr * fc * slope;
                    if (scale != 0) {
                        auto apply = [&](const Leg& b, const Gradient& grad) {
                            const double cross = scale * grad.angular;
                            fj = fj + a.u * (scale * grad.radial_j)
                                 + b.u * (cross * a.inv);
                            scatter(b, b.u * (scale * grad.radial_k)
                                           + a.u * (cross * b.inv));
                        };
                        for (int k = 0; k < size; ++k)
                            apply(first[k], cache[k]);
                        tail = cursor;
                        while (next_leg(tail, b)) {
                            environment(b, grad);
                            apply(b, grad);
                        }
                    }
                    scatter(a, fj);
                }
            };
            for (int j = 0; j < size; ++j)
                bond(first[j]);
            int next = cursor;
            Leg extra;
            while (next_leg(next, extra))
                bond(extra);
            if constexpr (Forces) {
                rows.fx[i] += fi.x();
                rows.fy[i] += fi.y();
                rows.fz[i] += fi.z();
            }
        }
        pass.store(chunk, energy, vir);
    });
    if (invalid_distance)
        throw std::invalid_argument(
            "Tersoff: physical and shifted distances must be positive");
    const double energy = pass.energy();
    f.meta.get(kEnergy) += energy;
    f.meta.get(kEnergyPair) += energy;
    if constexpr (Stress)
        pass.virial().flush_to(f.meta.get(kStress));
}

} // namespace ATV::cpu
