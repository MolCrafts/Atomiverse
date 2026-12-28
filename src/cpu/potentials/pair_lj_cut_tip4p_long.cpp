#include "atomiverse/cpu/potentials/pair_lj_cut_tip4p_long.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include <cmath>

namespace ATV::cpu {
PairLJCutTip4pLong::PairLJCutTip4pLong(int oxygen, int hydrogen, double d,
                                       double oh, double angle, double epsilon,
                                       double sigma, double lj, double coul,
                                       double g, bool shift,
                                       std::array<double, 3> lw,
                                       std::array<double, 3> cw, bool isolated)
    : reach_(std::max(lj, coul + 2 * d)), isolated_(isolated), oxygen_(oxygen),
      hydrogen_(hydrogen), epsilon_(epsilon), sigma6_(std::pow(sigma, 6)),
      lj2_(lj * lj), coul2_(coul * coul), g_(g) {
    if (!(oxygen != hydrogen && d >= 0 && oh > 0 && angle > 0
          && angle < units::pi && epsilon >= 0 && sigma > 0 && lj > 0
          && coul > 0 && g > 0 && std::isfinite(g)))
        throw std::invalid_argument(
            "PairLJCutTip4pLong requires distinct types, valid geometry, "
            "positive cutoffs and g");
    b_ = d / (oh * std::cos(angle / 2));
    double u = std::pow(sigma / lj, 6);
    shift_ = shift ? 4 * epsilon * u * (u - 1) : 0;
    auto set = [](md::SpecialScaleTable& table, const auto& w) {
        for (double v : w)
            if (!(v >= 0 && v <= 1))
                throw std::invalid_argument(
                    "special weights must lie in [0,1]");
        table.s12 = w[0];
        table.s13 = w[1];
        table.s14 = w[2];
    };
    set(lj_scale_, lw);
    set(coul_scale_, cw);
}
void PairLJCutTip4pLong::build(const BuildContext& ctx) {
    if (multi_rank_dd(ctx.runtime))
        throw std::invalid_argument("TIP4P long requires local execution");
    sites_.prepare(ctx.frame.nlocal());
    sites_.sites_source_ = nullptr;
    lj_scale_.rebuild(ctx.frame, ctx.frame.nlocal());
    coul_scale_.rebuild(ctx.frame, ctx.frame.nlocal());
}
void PairLJCutTip4pLong::launch(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    if (!ctx.runtime.md.pair_list)
        throw std::runtime_error("TIP4P requires a neighbor list");
    const auto& p = *ctx.runtime.md.pair_list;
    const int n = f.nlocal();
    auto& s = sites_;
    s.refresh(f, n, oxygen_, hydrogen_, b_, &p);
    if (ctx.forces_requested)
        s.clear_forces(n);
    auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
    auto fx = f.span(kAtom_fx), fy = f.span(kAtom_fy), fz = f.span(kAtom_fz);
    const auto& owners = f.meta.get(kTagIndex);
    auto tag = f.span(kAtom_tag);
    auto q = f.span(kAtom_charge);
    const double qq = ctx.runtime.units.coulomb_constant();
    double lj = 0, coul = 0;
    md::Voigt6 vir{};
    for (int ii = 0; ii < p.inum; ++ii) {
        const int i = p.ilist[ii];
        // Domain sorting changes rows after build. Resolve each owner once.
        const int li =
            lj_scale_.active() ? lj_scale_.tag_to_owner.at(tag[i]) : i;
        const int ci =
            coul_scale_.active() ? coul_scale_.tag_to_owner.at(tag[i]) : i;
        for (int k = p.firstneigh[i], end = k + p.numneigh[i]; k < end; ++k) {
            const int j = p.neighbors[k];
            // Periodic ghosts carry the image translation. Reuse the owner's
            // affine offset and accumulate both forces on physical rows.
            const int owner = j < n ? j : owners.at(tag[j]);
            auto tally = [&](double dx, double dy, double dz, double a, auto& X,
                             auto& Y, auto& Z) {
                const double ax = a * dx, ay = a * dy, az = a * dz;
                if (ctx.forces_requested) {
                    X[i] += ax;
                    X[owner] -= ax;
                    Y[i] += ay;
                    Y[owner] -= ay;
                    Z[i] += az;
                    Z[owner] -= az;
                }
                if (ctx.stress_requested) {
                    vir.v[0] += ax * dx;
                    vir.v[1] += ay * dy;
                    vir.v[2] += az * dz;
                    vir.v[3] += ax * dy;
                    vir.v[4] += ax * dz;
                    vir.v[5] += ay * dz;
                }
            };
            if (s.is_O_[i] && s.is_O_[owner] && epsilon_ > 0) {
                double dx = x[i] - x[j], dy = y[i] - y[j], dz = z[i] - z[j],
                       r2 = dx * dx + dy * dy + dz * dz;
                if (r2 < lj2_) {
                    double w = lj_scale_.scale_owner(li, tag[j]),
                           v = sigma6_ / (r2 * r2 * r2);
                    lj += w * (4 * epsilon_ * v * (v - 1) - shift_);
                    tally(dx, dy, dz, w * 24 * epsilon_ * v * (2 * v - 1) / r2,
                          fx, fy, fz);
                }
            }
            double dx = s.mx_[i] - s.mx_[owner], dy = s.my_[i] - s.my_[owner],
                   dz = s.mz_[i] - s.mz_[owner];
            if (j >= n) {
                dx += x[owner] - x[j];
                dy += y[owner] - y[j];
                dz += z[owner] - z[j];
            }
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= coul2_ || r2 == 0)
                continue;
            // LAMMPS 22Jul2025 PairLJCutTIP4PLong::compute, table 0.
            // Even a fully excluded pair must cancel the reciprocal contribution.
            double r = std::sqrt(r2), u = g_ * r, e = std::exp(-u * u),
                   t = 1 / (1 + 0.3275911 * u);
            double screen =
                t
                * (0.254829592
                   + t
                         * (-0.284496736
                            + t
                                  * (1.421413741
                                     + t * (-1.453152027 + t * 1.061405429))))
                * e;
            double a = screen - (1 - coul_scale_.scale_owner(ci, tag[j])),
                   c = qq * q[i] * q[j] / r;
            coul += c * a;
            tally(dx, dy, dz, c * (a + 1.12837917 * u * e) / r2, s.fx, s.fy,
                  s.fz);
        }
    }
    if (ctx.forces_requested)
        s.scatter(f, n, b_);
    lj_energy_ = lj;
    coul_energy_ = coul;
    const double energy = lj + coul;
    f.meta.get(kEnergy) += energy;
    f.meta.get(kEnergyPair) += energy;
    if (ctx.stress_requested)
        vir.flush_to(f.meta.get(kStress));
}
} // namespace ATV::cpu
