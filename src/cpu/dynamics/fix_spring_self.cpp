/// @file cpu/dynamics/fix_spring_self.cpp
/// @brief LAMMPS fix_spring_self.cpp (22 Jul 2025), constant stiffness.
#include "atomiverse/cpu/dynamics/fix_spring_self.h"

#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/dynamics/internal/move_origins.h"
#include "atomiverse/cpu/potentials/resolve_view.h"

namespace ATV::cpu::md {

FixSpringSelf::FixSpringSelf(double K, std::string direction,
                             std::optional<int> type_id)
    : k_(K), type_(type_id), axes_{direction.find('x') != std::string::npos,
                                   direction.find('y') != std::string::npos,
                                   direction.find('z') != std::string::npos} {
    if (!std::isfinite(K) || K <= 0)
        throw std::invalid_argument(
            "FixSpringSelf: K must be finite and positive");
    if (direction != "xyz" && direction != "xy" && direction != "xz"
        && direction != "yz" && direction != "x" && direction != "y"
        && direction != "z")
        throw std::invalid_argument(
            "FixSpringSelf: use xyz, xy, xz, yz, x, y or z");
}

void FixSpringSelf::build(const BuildContext& ctx) {
    if (owner_)
        throw std::runtime_error(
            "FixSpringSelf: use a separate spring per live driver");
    if (multi_rank_dd(ctx.runtime))
        throw std::runtime_error("FixSpringSelf: use a single rank");
    auto& f = ctx.frame;
    if (type_ && !f.has("atoms", "type"))
        throw std::invalid_argument(
            "FixSpringSelf: supply atoms.type_id for type selection");
    const int n = owned_count(ctx);
    const auto tags = f.span(kAtom_tag);
    const auto& index = f.meta.get(kTagIndex);
    for (int i = 0; i < n; ++i) {
        const auto it = index.find(tags[i]);
        if (it == index.end() || it->second != i)
            throw std::invalid_argument(
                "FixSpringSelf: provide unique indexed atom tags");
    }
    tags_.clear();
    for (auto& axis : origin_)
        axis.clear();
    const auto save = [&](int, TagInt tag, const auto& r) {
        tags_.push_back(tag);
        for (int d = 0; d < 3; ++d)
            origin_[d].push_back(r[d]);
    };
    if (type_) {
        internal::for_each_move_origin(f, n, *type_, save);
    } else {
        const auto image = f.span(kAtom_image);
        const auto x = f.span(kAtom_x), y = f.span(kAtom_y),
                   z = f.span(kAtom_z);
        for (int i = 0; i < n; ++i) {
            const auto shift = internal::image_offset(f.box, image, i);
            save(i, tags[i],
                 std::array<double, 3>{x[i] + shift[0], y[i] + shift[1],
                                       z[i] + shift[2]});
        }
    }
    rows_.resize(tags_.size());
    revision_ = 0;
    owner_ = &ctx.runtime;
}

void FixSpringSelf::launch(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    const int n = static_cast<int>(tags_.size());
    if (revision_ != f.row_revision()) {
        const ResolveView view(ctx);
        const auto tags = f.span(kAtom_tag);
        contiguous_ = true;
        for (int a = 0; a < n; ++a) {
            const int i = view.resolve(tags_[a]);
            if (i < 0 || i >= view.n_local() || tags[i] != tags_[a])
                throw std::runtime_error(
                    "FixSpringSelf: missing tethered atom tag");
            rows_[a] = i;
            contiguous_ &= i == rows_[0] + a;
        }
        revision_ = f.row_revision();
    }
    const auto image = f.span(kAtom_image);
    const auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
    const auto fx = f.span(kAtom_fx), fy = f.span(kAtom_fy),
               fz = f.span(kAtom_fz);
    double sum = 0;
    [[maybe_unused]] const int team = device::team_for(n, 4096);
#pragma omp parallel for schedule(static) reduction(+ : sum)                   \
    num_threads(team) if (team > 1)
    for (int a = 0; a < n; ++a) {
        const int i = contiguous_ ? rows_[0] + a : rows_[a];
        const auto shift = internal::image_offset(f.box, image, i);
        const double dx = axes_[0] ? x[i] + shift[0] - origin_[0][a] : 0;
        const double dy = axes_[1] ? y[i] + shift[1] - origin_[1][a] : 0;
        const double dz = axes_[2] ? z[i] + shift[2] - origin_[2][a] : 0;
        if (ctx.forces_requested) {
            fx[i] -= k_ * dx;
            fy[i] -= k_ * dy;
            fz[i] -= k_ * dz;
        }
        sum += dx * dx + dy * dy + dz * dz;
    }
    energy_ = 0.5 * k_ * sum;
    f.meta.get(kEnergy) += energy_;
}

void FixSpringSelf::destroy(const DestroyContext&) {
    owner_ = nullptr;
    tags_.clear();
    rows_.clear();
    for (auto& axis : origin_)
        axis.clear();
}

} // namespace ATV::cpu::md
