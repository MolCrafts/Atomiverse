// LAMMPS stable_22Jul2025 pair_zbl.cpp (set_coeff, compute) and pair_zbl_const.h.
#include "atomiverse/cpu/potentials/pair_zbl.h"
#include <cmath>
#include <stdexcept>

namespace ATV::cpu {
namespace {
constexpr double weights[] = {0.02817, 0.28022, 0.50986, 0.18175};
constexpr double decay[] = {0.20162, 0.40290, 0.94229, 3.19980};
} // namespace
PairZBL::PairZBL(double inner, double outer)
    : PairPotential(outer), inner_(inner) {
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
    const double bare = units.two_charge_force() * angstrom * angstrom;
    const double r = cutoff_, h = r - inner_;
    // Include every possible incoming species after domain migration.
    table_.resize(stride * stride);
    double screening[stride];
    for (int i = 1; i < stride; ++i)
        screening[i] = std::pow(i, 0.23) / (0.46850 * angstrom);
    for (int i = 1; i < stride; ++i)
        for (int j = 1; j <= i; ++j) {
            const double k = bare * i * j, inv = screening[i] + screening[j];
            double s0 = 0, s1 = 0, s2 = 0;
            for (int m = 0; m < 4; ++m) {
                double lambda = decay[m] * inv;
                double term = weights[m] * std::exp(-lambda * r);
                s0 += term;
                s1 += lambda * term;
                s2 += lambda * lambda * term;
            }
            const double v = k * s0 / r, d = -k * (s1 + s0 / r) / r,
                         dd = k * (s2 + 2 * (s1 + s0 / r) / r) / r;
            const Entry e{k, inv, (-3 * d + h * dd) / (h * h),
                          (2 * d - h * dd) / (h * h * h),
                          -v + h * d / 2 - h * h * dd / 12};
            if (!std::isfinite(e.a) || !std::isfinite(e.b)
                || !std::isfinite(e.c))
                throw std::invalid_argument(
                    "zbl switch cannot be represented for these radii");
            table_[i * stride + j] = table_[j * stride + i] = e;
        }
}
void PairZBL::compute(const LaunchContext& ctx) {
    const auto& f = ctx.frame;
    const auto z = f.span(kAtom_atomic_number);
    for (int i = 0; i < f.n_total(); ++i)
        if (z[i] <= 0 || z[i] >= stride)
            throw std::invalid_argument(
                "zbl requires atoms.atomic_number in 1..118");
    struct Kernel {
        const Entry* table;
        const int* z;
        double inner, rc2;
        double cutoff_sq() const { return rc2; }
        const Entry* row(int i) const { return table + stride * z[i]; }
        bool singular_at_zero(int, int) const { return true; }
        md::PairTerm operator()(const Entry* row, const md::PairSite& p,
                                const md::PairChunk&) const {
            const auto& e = row[z[p.j]];
            const double r = std::sqrt(p.r2), q = 1 / r,
                         x = -r * e.inverse_length;
            double s0 = 0, s1 = 0;
            for (int m = 0; m < 4; ++m) {
                double term = weights[m] * std::exp(decay[m] * x);
                s0 += term;
                s1 += decay[m] * term;
            }
            const double t = std::max(0., r - inner);
            return {q
                        * (e.scale * q * (s1 * e.inverse_length + s0 * q)
                           - t * t * (e.a + t * e.b)),
                    e.scale * q * s0 + e.c
                        + t * t * t * (e.a / 3 + t * e.b / 4)};
        }
    };
    const Kernel kernel{table_.data(), z.data(), inner_, cutoff_ * cutoff_};
    const auto* list = md::PairLoop::covering_list(ctx, kernel.rc2);
    if (!list)
        throw std::runtime_error("zbl requires a NeighborList covering outer");
    loop_.run(ctx, md::PairRows::of(*list), kernel).flush_to(ctx);
}
} // namespace ATV::cpu
