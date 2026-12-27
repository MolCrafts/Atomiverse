// LAMMPS stable_22Jul2025 pair_zbl.cpp (set_coeff, compute) and pair_zbl_const.h.
#include "atomiverse/cpu/potentials/pair_zbl.h"
#include <atomic>
#include <cmath>
#include <stdexcept>

// Match the separate products and sums in LAMMPS cutoff cancellation.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace ATV::cpu {
namespace {
constexpr double weights[] = {0.02817, 0.28022, 0.50986, 0.18175};
constexpr double decay[] = {0.20162, 0.40290, 0.94229, 3.19980};
// LAMMPS metal qqr2e (eV Angstrom). Convert the complete switched
// interaction to the run's Coulomb scale after cancellation.
constexpr double metal_scale = 14.399645;

// Universal screening phi(x), x = r/a. Centering each interval bounds
// |decay * dx| by 0.05. Even the derivative remainder is below 6e-18
// relative before rounding. Use direct exponentials beyond the table.
struct Screening {
    static constexpr int bins = 32;
    std::array<std::array<double, 10>, 64 * bins> coefficients{};
    Screening() {
        for (size_t i = 0; i < coefficients.size(); ++i) {
            const double center = (i + 0.5) / bins;
            for (int m = 0; m < 4; ++m) {
                double term = weights[m] * std::exp(-decay[m] * center);
                for (int n = 0; n < 10; ++n) {
                    coefficients[i][n] += term;
                    term *= -decay[m] / (n + 1);
                }
            }
        }
    }
    struct Derivatives {
        double value, slope, first_moment, second_moment;
    };
    static Derivatives direct(double r, double inv) {
        double value = 0, slope = 0, first = 0, second = 0;
        for (int m = 0; m < 4; ++m) {
            const double lambda = decay[m] * inv;
            const double exponential = std::exp(-lambda * r);
            const double term = weights[m] * exponential;
            value += term;
            // dzbldr and d2zbldr2 round these products differently.
            slope -= weights[m] * lambda * exponential;
            first += term * lambda;
            second += term * lambda * lambda;
        }
        return {value, slope, first, second};
    }
    std::pair<double, double> value_and_slope(double r, double inv,
                                              bool endpoint) const {
        const double x = r * inv;
        if (endpoint || x >= 64) {
            const auto d = direct(r, inv);
            return {d.value, d.slope};
        }
        const int i = static_cast<int>(x * bins);
        const double dx = x - (i + 0.5) / bins;
        const auto& c = coefficients[i];
        double value = c[9], slope = 0;
        for (int n = 8; n >= 0; --n) {
            slope = std::fma(slope, dx, value);
            value = std::fma(value, dx, c[n]);
        }
        return {value, slope * inv};
    }
};
const Screening screening;
} // namespace
PairZBL::PairZBL(double inner, double outer) : inner_(inner), cutoff_(outer) {
    if (!(inner > 0 && inner < outer && std::isfinite(outer * outer)))
        throw std::invalid_argument(
            "zbl requires finite radii 0 < inner < outer");
}
std::span<const GhostField> PairZBL::declare_ghosts() const {
    static constexpr std::array fields = {
        GhostField::read_stable(kAtom_atomic_number, "PairZBL")};
    return fields;
}
void PairZBL::build(const BuildContext& ctx) {
    loop_.build(ctx);
    const auto& units = ctx.runtime.units;
    units.physical();
    const double angstrom = units.length_from_angstrom(1.);
    const double r = cutoff_, h = r - inner_;
    // Include every possible incoming species after domain migration.
    table_.resize(stride * stride);
    double powers[stride];
    for (int i = 1; i < stride; ++i)
        powers[i] = std::pow(i, 0.23);
    const double q = 1 / r;
    for (int i = 1; i < stride; ++i)
        for (int j = 1; j <= i; ++j) {
            const double k = i * j * metal_scale,
                         inv = (powers[i] + powers[j]) / (0.46850 * angstrom);
            const auto s = Screening::direct(r, inv);
            const double v = k * s.value * q,
                         d = k * (s.slope - s.value * q) * q,
                         dd = k
                              * (s.second_moment + 2 * s.first_moment * q
                                 + 2 * s.value * q * q)
                              * q;
            const Entry e{k, inv, (-3 * d + h * dd) / (h * h),
                          (2 * d - h * dd) / (h * h * h),
                          -v + (h / 2) * d - (h * h / 12) * dd};
            if (!std::isfinite(e.a) || !std::isfinite(e.b)
                || !std::isfinite(e.c))
                throw std::invalid_argument(
                    "zbl switch cannot be represented for these radii");
            table_[i * stride + j] = table_[j * stride + i] = e;
        }
}
void PairZBL::launch(const LaunchContext& ctx) {
    const auto& f = ctx.frame;
    const auto z = f.span(kAtom_atomic_number);
    for (int i = 0; i < f.n_total(); ++i)
        if (z[i] <= 0 || z[i] >= stride)
            throw std::invalid_argument(
                "zbl requires atoms.atomic_number in 1..118");
    std::atomic<bool> singular{false};
    struct Kernel {
        const StorageReal *x, *y, *height;
        std::atomic<bool>& singular;
        const Entry* table;
        const int* z;
        double inner, rc2, direct_from, conversion;
        double cutoff_sq() const { return rc2; }
        const Entry* row(int i) const { return table + stride * z[i]; }
        bool singular_at_zero(int, int) const { return true; }
        md::PairTerm operator()(const Entry* row, const md::PairSite& p,
                                const md::PairChunk&) const {
            const auto& e = row[z[p.j]];
            const double r = std::sqrt(p.r2), q = 1 / r;
            const auto [s0, slope] = screening.value_and_slope(
                r, e.inverse_length, r >= direct_from);
            const double t = std::max(0., r - inner);
            const double derivative =
                e.scale * (slope - s0 * q) * q + t * t * (e.a + t * e.b);
            const double energy =
                e.scale * s0 * q + e.c + t * t * t * (e.a / 3 + (e.b / 4) * t);
            return {-q * derivative * conversion, energy * conversion};
        }
        // LAMMPS PairZBL::compute tests the cutoff and scatters in one
        // pass. Keep PairLoop's row partition and thread-local force rows.
        void walk(const md::PairRows& list, int begin, int end,
                  md::ForceRows out, md::PairAcc& acc, bool forces,
                  bool virial) const {
            for (int ii = begin; ii < end; ++ii) {
                const int i = list.ilist[ii];
                const auto* ri = row(i);
                const double xi = x[i], yi = y[i], zi = height[i];
                double fx = 0, fy = 0, fz = 0;
                const int off = list.firstneigh[i];
                for (int k = 0; k < list.numneigh[i]; ++k) {
                    const int j = list.neighbors[off + k];
                    const double dx = xi - x[j], dy = yi - y[j],
                                 dz = zi - height[j];
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 >= rc2)
                        continue;
                    if (r2 == 0) {
                        singular.store(true, std::memory_order_relaxed);
                        continue;
                    }
                    const auto term =
                        (*this)(ri, {j, off + k, k, r2, dx, dy, dz}, {});
                    acc.energy += term.energy;
                    const double a = dx * term.fpair, b = dy * term.fpair,
                                 c = dz * term.fpair;
                    if (forces) {
                        fx += a;
                        fy += b;
                        fz += c;
                        out.fx[j] -= a;
                        out.fy[j] -= b;
                        out.fz[j] -= c;
                    }
                    if (virial)
                        acc.virial.add_pair(dx, dy, dz, a, b, c);
                }
                if (forces) {
                    out.fx[i] += fx;
                    out.fy[i] += fy;
                    out.fz[i] += fz;
                }
            }
        }
    };
    const auto& units = ctx.runtime.units;
    const double angstrom = units.length_from_angstrom(1.);
    // Energy vanishes cubically. In the last 1/64 of the switch,
    // interpolation roundoff is amplified by roughly 64^3 or more.
    const Kernel kernel{f.span(kAtom_x),
                        f.span(kAtom_y),
                        f.span(kAtom_z),
                        singular,
                        table_.data(),
                        z.data(),
                        inner_,
                        cutoff_ * cutoff_,
                        cutoff_ - (cutoff_ - inner_) / 64,
                        units.two_charge_force() * angstrom * angstrom
                            / metal_scale};
    const auto* list = md::PairLoop::covering_list(ctx, kernel.rc2);
    if (!list)
        throw std::runtime_error("zbl requires a NeighborList covering outer");
    const auto totals = loop_.run(ctx, md::PairRows::of(*list), kernel);
    if (singular.load(std::memory_order_relaxed))
        throw std::runtime_error("zbl requires noncoincident nuclei");
    totals.flush_to(ctx);
}
} // namespace ATV::cpu
