#include "atomiverse/cpu/potentials/improper_distance_harmonic.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "internal/resolve_impropers.h"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
ImproperDistanceHarmonic::ImproperDistanceHarmonic(std::vector<double> K, std::vector<double> target,
                                                   Coordinate coordinate)
    : K_(std::move(K)), target_(std::move(target)), coordinate_(coordinate)
{
    if (coordinate != Coordinate::distance && coordinate != Coordinate::squared_distance)
        throw std::invalid_argument("ImproperDistanceHarmonic: unknown coordinate");
    if (K_.empty() || K_.size() != target_.size())
        throw std::invalid_argument("ImproperDistanceHarmonic requires matching nonempty K and target");
    for (std::size_t i = 0; i < K_.size(); ++i)
        if (!std::isfinite(K_[i]) || !std::isfinite(target_[i]))
            throw std::invalid_argument("ImproperDistanceHarmonic requires finite K and target");
}

void ImproperDistanceHarmonic::build(const BuildContext& ctx)
{
    cache_.flat.reserve(std::size_t{5} * ctx.frame.capacity() * ctx.frame.meta.get(kImproperPerAtom));
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void ImproperDistanceHarmonic::compute(const LaunchContext& ctx)
{
    internal::resolve_impropers(ctx, cache_, K_.size(), "ImproperDistanceHarmonic");
    if (cache_.flat.empty())
        return;
    auto& f = ctx.frame;
    const StorageReal* __restrict x = f.span(kAtom_x);
    const StorageReal* __restrict y = f.span(kAtom_y);
    const StorageReal* __restrict z = f.span(kAtom_z);
    const auto arm = [&](int a, int b) {
        Vec3 r{static_cast<double>(x[b]) - x[a], static_cast<double>(y[b]) - y[a], static_cast<double>(z[b]) - z[a]};
        f.box.min_image(r.x(), r.y(), r.z());
        return r;
    };
    std::atomic<bool> invalid{false};
    md::ForcePass forces(ctx);
    const auto evaluate = [&]<bool squared>() {
        forces.for_each_chunk(static_cast<int>(cache_.flat.size() / 5),
                              [&](int c, int begin, int end, md::ForceRows tf) {
                                  double energy = 0;
                                  md::Voigt6 virial;
                                  for (std::ptrdiff_t t = begin; t < end; ++t)
                                  {
                                      const int* row = cache_.flat.data() + 5 * t;
                                      const int i = row[0], j = row[1], k = row[2], l = row[3], type = row[4];
                                      const Vec3 u = arm(j, k), v = arm(k, l), w = arm(i, l);
                                      const Vec3 normal = u.cross(v);
                                      double area = normal.norm();
                                      if (!(area > 0 && std::isfinite(area)))
                                      {
                                          // A finite cross product can underflow or overflow when squared.
                                          area = std::hypot(normal.x(), normal.y(), normal.z());
                                          if (!(area > 0 && std::isfinite(area)))
                                          {
                                              invalid = true;
                                              continue;
                                          }
                                      }
                                      const Vec3 n = normal / area;
                                      const double d = -n.dot(w);
                                      const double delta = (squared ? d * d : d) - target_[type];
                                      const double scaled = K_[type] * delta;
                                      energy += scaled * delta;
                                      if (!ctx.forces_requested && !ctx.stress_requested)
                                          continue;

                                      // For g = dE/dd, differentiating n projects w onto the plane.
                                      // dE = -g n·dw - p·(du × v + u × dv). Collect each endpoint once.
                                      const double g = squared ? 4 * d * scaled : 2 * scaled;
                                      const Vec3 p = (w + n * d) * (g / area);
                                      const Vec3 gn = n * g;
                                      const Vec3 pu = p.cross(u);
                                      const Vec3 fj = p.cross(v);
                                      const Vec3 fk = (fj + pu) * (-1);
                                      const Vec3 fl = gn + pu;
                                      if (ctx.forces_requested)
                                      {
                                          const auto scatter = [&](int atom, const Vec3& force) {
                                              tf.fx[atom] += force.x();
                                              tf.fy[atom] += force.y();
                                              tf.fz[atom] += force.z();
                                          };
                                          scatter(i, gn * (-1));
                                          scatter(j, fj);
                                          scatter(k, fk);
                                          scatter(l, fl);
                                      }
                                      if (ctx.stress_requested)
                                      {
                                          const auto tally = [&](const Vec3& r, const Vec3& force) {
                                              virial.add_pair(r.x(), r.y(), r.z(), force.x(), force.y(), force.z());
                                          };
                                          tally(arm(i, j), fj);
                                          tally(arm(i, k), fk);
                                          tally(w, fl);
                                      }
                                  }
                                  forces.store(c, energy, virial);
                              });
    };
    if (coordinate_ == Coordinate::squared_distance)
        evaluate.operator()<true>();
    else
        evaluate.operator()<false>();
    if (invalid)
        throw std::runtime_error("ImproperDistanceHarmonic: plane JKL needs a finite nonzero normal");
    const double total = forces.energy();
    f.meta.get(kEnergy) += total;
    f.meta.get(kEnergyImproper) += total;
    if (ctx.stress_requested)
        forces.virial().flush_to(f.meta.get(kStress));
}

void ImproperDistanceHarmonic::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
