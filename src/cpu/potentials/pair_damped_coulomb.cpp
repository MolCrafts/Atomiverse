#include "atomiverse/cpu/potentials/pair_damped_coulomb.h"
#include "atomiverse/cpu/potentials/ewald_erfc.h"

namespace ATV::cpu {
namespace {
template <bool DSF, bool Special>
struct DampedKernel {
    const potentials::internal::DampedCoulomb<DSF>& law;
    const StorageReal* q;
    double constant;
    std::array<double, 3> excluded;
    const TagInt* tags = nullptr;
    decltype(std::declval<const Frame&>().span(kAtom_nspecial)) counts{};
    decltype(std::declval<const Frame&>().span(kAtom_special)) partners{};

    struct Row {
        int i;
        double kqi;
    };
    double cutoff_sq() const { return law.cutoff_sq; }
    Row row(int i) const { return {i, constant * q[i]}; }
    bool skip(const Row& row) const { return row.kqi == 0; }

    void prepare(const Row&, const double* r2, int n,
                 md::PairChunk& chunk) const {
        using B = xsimd::batch<double>;
        const B alpha(law.alpha);
        const B inv_alpha(law.alpha == 0 ? 0 : 1 / law.alpha);
        for (int k = 0; k < n; k += B::size) {
            const B rr = B::load_aligned(r2 + k);
            const B r = xsimd::sqrt(rr);
            const B inv = B(1) / r;
            const B x = alpha * r;
            B screened, gaussian;
            if constexpr (DSF) {
                gaussian = xsimd::exp(-x * x);
                screened = law.dsf_erfc(x, gaussian);
            } else {
                md::ewald_erfc_exp(x, inv_alpha * inv, screened, gaussian);
            }
            const auto result = law.factors(rr, r, inv, screened, gaussian);
            result.energy.store_aligned(chunk.a + k);
            result.fpair.store_aligned(chunk.b + k);
        }
    }
    md::PairTerm operator()(const Row& row, const md::PairSite& p,
                            const md::PairChunk& chunk) const {
        const double qq = row.kqi * q[p.j];
        double energy = qq * chunk.a[p.k], force = qq * chunk.b[p.k];
        if constexpr (Special) {
            for (int a = 0; a < counts(row.i, 2); ++a) {
                if (partners(row.i, a) != tags[p.j])
                    continue;
                const int shell =
                    (a >= counts(row.i, 0)) + (a >= counts(row.i, 1));
                const double bare = excluded[shell] * qq / std::sqrt(p.r2);
                energy -= bare;
                force -= bare / p.r2;
                break;
            }
        }
        return {force, energy};
    }
};
} // namespace
namespace internal {
template <bool DSF>
DampedPair<DSF>& DampedPair<DSF>::set_special_bonds(double s12, double s13,
                                                    double s14) & {
    potentials::internal::DampedCoulomb<DSF>::validate_weights(s12, s13, s14);
    excluded_ = {1 - s12, 1 - s13, 1 - s14};
    return *this;
}
template <bool DSF>
DampedPair<DSF>& DampedPair<DSF>::set_coulomb_constant(double k) & {
    potentials::internal::DampedCoulomb<DSF>::validate_constant(k);
    constant_ = k;
    return *this;
}

template <bool DSF>
void DampedPair<DSF>::build(const BuildContext& ctx) {
    const auto& frame = ctx.frame;
    if (excluded_ != std::array<double, 3>{} && frame.has_bonded()) {
        const auto bonds = frame.span(kAtom_num_bond);
        const auto counts = frame.span(kAtom_nspecial);
        for (int i = 0; i < owned_count(ctx); ++i)
            if (bonds[i] && !counts(i, 0))
                throw std::invalid_argument(
                    "Coulomb shell weights require Frame::build_special_list() "
                    "after adding bonds");
    }
    loop_.build(ctx);
}

template <bool DSF>
void DampedPair<DSF>::compute(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    if (!ctx.runtime.md.pair_list)
        throw std::runtime_error("Add a NeighborList before damped Coulomb");
    const auto rows = md::PairRows::of(*ctx.runtime.md.pair_list);
    const Frame& frame = f;
    const StorageReal* q = frame.span(kAtom_charge);
    const double k =
        constant_ > 0 ? constant_ : ctx.runtime.units.coulomb_constant();
    const auto sums = [&] {
        if (!frame.has_bonded() || excluded_ == std::array<double, 3>{})
            return loop_.run(ctx, rows,
                             DampedKernel<DSF, false>{law_, q, k, excluded_});
        return loop_.run(ctx, rows,
                         DampedKernel<DSF, true>{law_, q, k, excluded_,
                                                 frame.span(kAtom_tag).data(),
                                                 frame.span(kAtom_nspecial),
                                                 frame.span(kAtom_special)});
    }();
    // Count isolated owners too, and never count periodic images.
    const int owned = owned_count(ctx);
    double q2 = 0;
    for (int i = 0; i < owned; ++i)
        q2 += static_cast<double>(q[i]) * q[i];
    const double energy = sums.energy + k * law_.self * q2;
    f.meta.get(kEnergy) += energy;
    f.meta.get(kEnergyPair) += energy;
    if (ctx.stress_requested)
        sums.virial.flush_to(f.meta.get(kStress));
}
template class DampedPair<true>;
template class DampedPair<false>;
} // namespace internal
} // namespace ATV::cpu
