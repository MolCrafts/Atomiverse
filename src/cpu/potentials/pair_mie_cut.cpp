/// @brief LAMMPS 22 Jul 2025 Update 4, PairMIECut::init_one and compute.
#include "atomiverse/cpu/potentials/pair_mie_cut.h"

#include <cmath>
#include <stdexcept>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu {

PairMieCut::PairMieCut(double epsilon, double sigma, double n, double m,
                       double cutoff, bool shift, std::array<double, 3> special)
    : PairPotential(0), table_(epsilon, sigma, n, m, cutoff, shift, special) {
    cutoff_ = table_.max_cutoff;
}

PairMieCut::PairMieCut(
    const std::map<std::pair<int, int>, std::vector<double>>& coeffs,
    double cutoff, const std::string& mix, bool shift,
    std::array<double, 3> special)
    : PairPotential(0), table_(coeffs, cutoff, mix, shift, special) {
    cutoff_ = table_.max_cutoff;
}

std::span<const GhostField> PairMieCut::declare_ghosts() const {
    static constexpr std::array fields = {
        GhostField::read_stable(kAtom_type, "PairMieCut")};
    if (table_.width)
        return fields;
    return {};
}

void PairMieCut::build(const BuildContext& ctx) {
    loop_.reset();
    special_.build(ctx.frame, table_.weights[0], table_.weights[1],
                   table_.weights[2]);
}

void PairMieCut::compute(const LaunchContext& ctx) {
    const auto& f = ctx.frame;
    const int* types = nullptr;
    if (table_.width) {
        if (!f.has("atoms", kAtom_type.key))
            throw std::invalid_argument(
                "mie/cut requires atoms.type_id for typed coefficients");
        types = f.span(kAtom_type).data();
        for (int i = 0; i < f.n_total(); ++i)
            if (static_cast<std::size_t>(types[i]) >= table_.width)
                throw std::invalid_argument(
                    "mie/cut needs coefficients for every atoms.type_id");
    }
    const double rc2 = cutoff_ * cutoff_;
    const auto* list = md::PairLoop::covering_list(ctx, rc2);
    if (!list)
        throw std::runtime_error(
            "mie/cut requires a NeighborList covering every pair cutoff");
    const auto view = special_.rows(f, *list);
    using Entry = potentials::internal::MieCutTable::Entry;
    auto walk = [&]<bool LJ>() {
        struct Kernel {
            const Entry* table;
            std::size_t width;
            const int* type;
            double outer;
            const double* scales;
            double cutoff_sq() const { return outer; }
            const Entry* row(int i) const {
                return type ? table + width * type[i] : table;
            }
            const Entry& coeff(const Entry* row, int j) const {
                return row[type ? type[j] : 0];
            }
            bool singular_at_zero(int i, int j) const {
                return coeff(row(i), j).interacting;
            }
            void prepare(const Entry* row, const double* r2, const int* j,
                         int count, md::PairChunk& c) const
                requires(!LJ)
            {
                using B = xsimd::batch<double>;
                constexpr int W = static_cast<int>(B::size);
                for (int k = 0; k < count; ++k) {
                    const auto& e = coeff(row, j[k]);
                    const bool active = e.separated && r2[k] < e.rc2;
                    c.a[k] = active ? e.n / 2 : 0;
                    c.b[k] = active ? e.m / 2 : 0;
                }
                for (int k = count; k % W; ++k)
                    c.a[k] = c.b[k] = 0;
                for (int k = 0; k < count; k += W) {
                    const B logq = -xsimd::log(B::load_unaligned(r2 + k));
                    xsimd::exp(logq * B::load_aligned(c.a + k))
                        .store_aligned(c.a + k);
                    xsimd::exp(logq * B::load_aligned(c.b + k))
                        .store_aligned(c.b + k);
                }
            }
            potentials::PairContribution<double>
            operator()(const Entry* row, const md::PairSite& p,
                       const md::PairChunk& c) const {
                const auto& e = coeff(row, p.j);
                if (p.r2 >= e.rc2 || p.r2 == 0)
                    return {};
                const double q = 1 / p.r2;
                const double s = LJ ? q * q * q : c.b[p.k],
                             r = LJ ? s * s : c.a[p.k];
                const double w = scales ? scales[p.entry] : 1;
                if (!e.separated || !std::isnormal(r) || !std::isnormal(s))
                    return e.radial(std::sqrt(p.r2), w);
                // Even well-separated exponents can produce nearly equal
                // powers near sigma or when both exponents are tiny.
                const double rep = e.a * r, attr = e.b * s;
                const double energy = rep - attr;
                if (std::abs(energy) < 0.001 * attr)
                    return e.radial(std::sqrt(p.r2), w);
                return {w * (e.na * r - e.mb * s) * q, w * (energy - e.offset)};
            }
            // Lists exceeding the reserved special-row cache use direct weights.
            md::PairTerm term(const Entry* row, int j, double w,
                              double r2) const {
                const auto& e = coeff(row, j);
                if (r2 >= e.rc2)
                    return {};
                const auto value = e.radial(std::sqrt(r2), w);
                return {value.fpair, value.energy};
            }
        };
        const Kernel kernel{table_.entries.data(), table_.width, types, rc2,
                            view.scales};
        if (view.direct)
            loop_
                .run(ctx, view.rows,
                     internal::SpecialPairRows::Direct{kernel,
                                                       special_.topology(f)})
                .flush_to(ctx);
        else
            loop_.run(ctx, view.rows, kernel).flush_to(ctx);
    };
    if (table_.lj)
        walk.template operator()<true>();
    else
        walk.template operator()<false>();
}
} // namespace ATV::cpu
