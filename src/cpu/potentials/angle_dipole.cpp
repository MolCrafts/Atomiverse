/// @file cpu/potentials/angle_dipole.cpp
/// @brief Single-leg dipole restraint with an equal and opposite force couple.
#include "atomiverse/cpu/potentials/angle_dipole.h"
#include "atomiverse/core/vec3.h"
#include "internal/local_partner.h"
#include <algorithm>
#include <cmath>

namespace ATV::cpu
{
AngleDipole::AngleDipole(std::vector<double> K, std::vector<double> gamma0)
    : K_(std::move(K)), gamma0_(std::move(gamma0)), cos0_(gamma0_)
{
    if (K_.empty() || K_.size() != gamma0_.size())
        throw std::invalid_argument("AngleDipole requires equal nonempty K and gamma0 tables");
    for (std::size_t i = 0; i < K_.size(); ++i)
    {
        if (!std::isfinite(K_[i]) || !std::isfinite(gamma0_[i]))
            throw std::invalid_argument("AngleDipole requires finite K and gamma0");
        cos0_[i] = std::cos(gamma0_[i]);
    }
}

std::span<const GhostField> AngleDipole::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_each_step(kPointMoments[0], "AngleDipole"),
                                          GhostField::read_each_step(kPointMoments[1], "AngleDipole"),
                                          GhostField::read_each_step(kPointMoments[2], "AngleDipole"),
                                          GhostField::reduce_to_owner(kPointTorques[0], "AngleDipole"),
                                          GhostField::reduce_to_owner(kPointTorques[1], "AngleDipole"),
                                          GhostField::reduce_to_owner(kPointTorques[2], "AngleDipole")};
    return fields;
}

void AngleDipole::build(const BuildContext& ctx)
{
    auto& f = ctx.frame;
    auto& atoms = f.block("atoms");
    for (auto key : kPointMoments)
    {
        if (!f.has("atoms", key.key) || atoms.unset(key.key) || std::as_const(f).span(key).cols() != 1)
            throw std::runtime_error("AngleDipole requires scalar atoms.mux, muy and muz for every site");
    }
    for (auto key : kPointTorques)
    {
        if (!f.has("atoms", key.key))
            atoms.insert(key.key, kTorqueColumn);
        if (f.span(key).cols() != 1)
            throw std::runtime_error("AngleDipole requires scalar atoms.tqx, tqy and tqz");
    }
    cache_.flat.reserve(3ULL * f.capacity() * f.meta.get(kAnglePerAtom));
    if (auto* arena = ctx.runtime.md.chunk_forces)
    {
        arena->reserve(device::max_team(), f.capacity());
        torques_.reserve(device::max_team(), f.capacity());
    }
}

std::string_view AngleDipole::resolve_(const LaunchContext& ctx)
{
    const auto& f = ctx.frame;
    const auto count = f.span(kAtom_num_angle);
    const auto partners = f.span(kAtom_angle_atom);
    const auto types = f.span(kAtom_angle_type);
    const auto slots = f.meta.get(kAnglePerAtom);
    const md::ResolveView rows(ctx);
    const auto resolve = internal::local_partner(ctx, rows);
    cache_.flat.clear();
    cache_.dropped_at_build = 0;
    for (int j = 0; j < rows.n_local(); ++j)
    {
        if (count[j] < 0 || count[j] > slots)
            return "invalid angle count on Frame";
        for (int a = 0; a < count[j]; ++a)
        {
            const int type = types(j, a);
            if (type < 0 || static_cast<std::size_t>(type) >= K_.size())
                return "supply K and gamma0 for every raw angle type";
            const int i = resolve(partners(j, 2 * a));
            const int k = resolve(partners(j, 2 * a + 1));
            if (i < 0 || k < 0)
            {
                ++cache_.dropped_at_build;
                continue;
            }
            if (i == j || i == k || j == k)
                return "supply three distinct tags per angle";
            if (cache_.flat.size() + 3 > cache_.flat.capacity())
                return "restart the run after expanding the topology";
            cache_.flat.insert(cache_.flat.end(), {i, j, type});
        }
    }
    return {};
}

void AngleDipole::launch(const LaunchContext& ctx)
{
    const bool rebuild = cache_.stale(ctx);
    auto invalid = rebuild ? resolve_(ctx) : std::string_view{};
    auto& f = ctx.frame;
    const StorageReal* mx = f.span(kPointMoments[0]);
    const StorageReal* my = f.span(kPointMoments[1]);
    const StorageReal* mz = f.span(kPointMoments[2]);
    const auto moment = [&](int i) { return Vec3{mx[i], my[i], mz[i]}; };

    // Moments can change even when the tuples are current. Check them before
    // any rank writes forces, sharing the topology reduction with empty ranks.
    const int n = static_cast<int>(cache_.flat.size() / 3);
    for (std::ptrdiff_t a = 0; a < n; ++a)
    {
        const double m2 = moment(cache_.flat[3 * a]).norm_squared();
        if (!(m2 > 0) || !std::isfinite(m2))
        {
            if (invalid.empty())
                invalid = "supply a finite nonzero moment at the first site of each angle";
            break;
        }
    }
    cache_.require_complete(ctx, "AngleDipole", invalid);
    if (rebuild)
        cache_.mark_built(ctx);
    if (!n)
        return;

    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);
    md::ForcePass forces(ctx);
    const int team = forces.team(n);
    const bool force = ctx.forces_requested;
    const bool buffered = force && team > 1;
    md::ForceRows direct{f.span(kPointTorques[0]).data(), f.span(kPointTorques[1]).data(),
                         f.span(kPointTorques[2]).data()};
    if (buffered)
    {
        torques_.bind(f, true, kPointTorques);
        torques_.open(team, f.n_total());
    }
    // Owners j are ordered by resolve_(). Dipoles i can be on either side
    // of that range, including in the ghost shell. Only i receives torque.
    const int* tuples = cache_.flat.data();
    const auto dipoles = [tuples](int begin, int end) {
        int lo = tuples[3 * std::ptrdiff_t{begin}];
        int hi = lo;
        for (std::ptrdiff_t a = begin + 1; a < end; ++a)
        {
            lo = std::min(lo, tuples[3 * a]);
            hi = std::max(hi, tuples[3 * a]);
        }
        return std::pair{lo, hi + 1};
    };
    const auto window = [&](int begin, int end) {
        if (!buffered || begin == end)
            return std::pair{0, 0};
        const auto [lo, hi] = dipoles(begin, end);
        return std::pair{std::min(lo, tuples[3 * std::ptrdiff_t{begin} + 1]),
                         std::max(hi, tuples[3 * std::ptrdiff_t{end} - 2] + 1)};
    };
    forces.for_each_chunk(n, f.n_total(), md::ForcePass::kMinTermsPerThread, window,
                          [&](int c, int begin, int end, md::ForceRows df) {
                              auto tq = direct;
                              if (buffered && begin != end)
                              {
                                  const auto [lo, hi] = dipoles(begin, end);
                                  tq = torques_.slot(c, lo, hi);
                              }
                              double energy = 0;
                              for (int a = begin; a < end; ++a)
                              {
                                  const int* tuple = tuples + 3 * std::ptrdiff_t{a};
                                  const int i = tuple[0];
                                  const int j = tuple[1];
                                  const int type = tuple[2];
                                  const Vec3 mu = moment(i);
                                  Vec3 d{static_cast<double>(x[j]) - x[i], static_cast<double>(y[j]) - y[i],
                                         static_cast<double>(z[j]) - z[i]};
                                  f.box.min_image(d.x(), d.y(), d.z());
                                  const double r2 = d.norm_squared();
                                  if (r2 < 1e-200)
                                      continue;
                                  const double inv = 1 / std::sqrt(mu.norm_squared() * r2);
                                  const double delta = mu.dot(d) * inv - cos0_[type];
                                  const double kd = K_[type] * delta;
                                  const Vec3 tau = d.cross(mu) * (2 * kd * inv);
                                  if (force)
                                  {
                                      tq.fx[i] += tau.x();
                                      tq.fy[i] += tau.y();
                                      tq.fz[i] += tau.z();
                                  }
                                  // The zero-couple convention suppresses the tally even on energy-only passes.
                                  const Vec3 h = d.cross(tau);
                                  if (h.norm_squared() < 1e-200)
                                      continue;
                                  energy += kd * delta;
                                  if (force)
                                  {
                                      // d is perpendicular to tau, so |h| = |d| |tau| and d x F_R = -tau.
                                      const Vec3 fr = h * (1 / r2);
                                      df.fx[j] += fr.x();
                                      df.fy[j] += fr.y();
                                      df.fz[j] += fr.z();
                                      df.fx[i] -= fr.x();
                                      df.fy[i] -= fr.y();
                                      df.fz[i] -= fr.z();
                                  }
                              }
                              forces.store(c, energy, {});
                          });
    if (buffered)
        torques_.flush();
    f.meta.get(kEnergy) += forces.energy();
    f.meta.get(kEnergyAngle) += forces.energy();
}

void AngleDipole::destroy(const DestroyContext& /*ctx*/)
{
    cache_.clear();
    torques_.clear();
}
} // namespace ATV::cpu
