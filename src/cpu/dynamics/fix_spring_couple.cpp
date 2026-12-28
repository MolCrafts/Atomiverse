/// @brief LAMMPS 22 Jul 2025 fix_spring.cpp, FixSpring::spring_couple.
#include "atomiverse/cpu/dynamics/fix_spring_couple.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/dynamics/internal/move_origins.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::md {
FixSpringCouple::FixSpringCouple(double K, int group_a, int group_b,
                                 std::array<std::optional<double>, 3> offset,
                                 double r0)
    : k_(K), r0_(r0), a_(group_a), b_(group_b), offset_(offset) {
    if (a_ <= 0 || b_ <= 0 || a_ == b_
        || !std::has_single_bit(static_cast<unsigned>(a_))
        || !std::has_single_bit(static_cast<unsigned>(b_)))
        throw std::invalid_argument(
            "FixSpringCouple: choose two distinct positive group bits");
    if (!std::isfinite(K) || K <= 0 || !std::isfinite(r0) || r0 < 0)
        throw std::invalid_argument(
            "FixSpringCouple: supply finite K > 0 and r0 >= 0");
    for (auto v : offset)
        if (v && !std::isfinite(*v))
            throw std::invalid_argument(
                "FixSpringCouple: supply finite offsets or None");
}
void FixSpringCouple::build(const BuildContext& ctx) {
    if (multi_rank_dd(ctx.runtime) || ctx.runtime.md.respa)
        throw std::runtime_error("FixSpringCouple: use single-rank Verlet");
    if (!ctx.frame.has("atoms", "group_mask")
        || !ctx.frame.has("atoms", "mass"))
        throw std::invalid_argument(
            "FixSpringCouple: supply atoms.group_mask and atoms.mass");
}
void FixSpringCouple::launch(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    const auto mask = f.span(kAtomGroupMask);
    const auto m = f.span(kAtom_mass);
    const auto image = f.span(kAtom_image);
    const auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
    const int n = owned_count(ctx);
    [[maybe_unused]] const int team = device::team_for(n, 4096);
    double ma = 0, mb = 0, ax = 0, ay = 0, az = 0, bx = 0, by = 0, bz = 0;
    bool invalid = false;
#pragma omp parallel for schedule(static)                                      \
    reduction(+ : ma, mb, ax, ay, az, bx, by, bz) reduction(|| : invalid)      \
    num_threads(team) if (team > 1)
    for (int i = 0; i < n; ++i) {
        invalid |= mask[i] < 0;
        if (!(mask[i] & (a_ | b_)))
            continue;
        invalid |= !(m[i] > 0);
        const auto h = internal::image_offset(f.box, image, i);
        const double u = m[i] * (x[i] + h[0]), v = m[i] * (y[i] + h[1]),
                     w = m[i] * (z[i] + h[2]);
        if (mask[i] & a_) {
            ma += m[i];
            ax += u;
            ay += v;
            az += w;
        }
        if (mask[i] & b_) {
            mb += m[i];
            bx += u;
            by += v;
            bz += w;
        }
    }
    if (invalid || !std::isfinite(ma) || !std::isfinite(mb) || ma <= 0
        || mb <= 0)
        throw std::invalid_argument(
            "FixSpringCouple: use nonnegative masks and nonempty groups with "
            "finite positive masses");
    std::array<double, 3> d{bx / mb - ax / ma, by / mb - ay / ma,
                            bz / mb - az / ma};
    double rr = 0;
    for (int j = 0; j < 3; ++j) {
        d[j] = offset_[j] ? d[j] - *offset_[j] : 0;
        rr += d[j] * d[j];
    }
    const double r = std::max(std::sqrt(rr), 1e-10), s = r - r0_;
    energy_ = 0.5 * k_ * s * s;
    f.meta.get(kEnergy) += energy_;
    signed_magnitude_ = k_ * s * std::sqrt(rr) / r;
    std::array<double, 3> fa, fb;
    for (int j = 0; j < 3; ++j) {
        force_[j] = k_ * s / r * d[j];
        fa[j] = force_[j] / ma;
        fb[j] = force_[j] / mb;
    }
    if (!ctx.forces_requested)
        return;
    const auto fx = f.span(kAtom_fx), fy = f.span(kAtom_fy),
               fz = f.span(kAtom_fz);
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
    for (int i = 0; i < n; ++i) {
        if (mask[i] & a_) {
            fx[i] += m[i] * fa[0];
            fy[i] += m[i] * fa[1];
            fz[i] += m[i] * fa[2];
        }
        if (mask[i] & b_) {
            fx[i] -= m[i] * fb[0];
            fy[i] -= m[i] * fb[1];
            fz[i] -= m[i] * fb[2];
        }
    }
}
} // namespace ATV::cpu::md
