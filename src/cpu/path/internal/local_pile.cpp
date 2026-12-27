#include "atomiverse/cpu/path/internal/local_pile.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/path/internal/pimd_modes.h"

namespace ATV::cpu::path::internal {

LocalPile::LocalPile(int beads, std::size_t width, double mass,
                     double thermal_energy, double spring, double dt,
                     double tau, std::uint64_t seed)
    : dt(dt), mass(mass), thermal_energy(thermal_energy), seed(seed),
      width_(width), batches_(width / batch + (width % batch != 0)) {
    if (beads < 2 || !width)
        throw std::invalid_argument("PILE: invalid modal dimensions");
    for (double value : {mass, thermal_energy, spring, dt, tau})
        if (!(value > 0) || !std::isfinite(value))
            throw std::invalid_argument(
                "PILE: expected finite positive parameters");

    modes.reserve(beads);
    for (int j = 0; j < beads; ++j) {
        // The external trap affects rotation only.
        const double link = PimdModes::link(j, beads);
        const double gamma =
            j ? 2 * std::sqrt(spring * link * link / mass) : 1 / tau;
        const double decay = gamma * dt;
        const double a = std::exp(-0.5 * decay);
        const double b = std::sqrt(thermal_energy / mass * -std::expm1(-decay));
        if (!std::isfinite(b) || !(b > 0))
            throw std::invalid_argument("PILE: invalid noise scale");
        modes.push_back({a, b});
    }

    // Each fixed part of a modal row owns its stream, including the cached
    // Gaussian partner, regardless of the thread team or run boundaries.
    md::internal::GaussStream keys{seed ^ 0x50494c455f4f5521ULL};
    streams_.resize(beads * batches_);
    for (auto& stream : streams_)
        stream.s = keys.next_u64();
}

void LocalPile::half_step(std::span<double> velocities) {
    if (velocities.size() != width_ * modes.size())
        throw std::invalid_argument("PILE: wrong modal velocity count");
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (velocities.size() >= 16384)
#endif
    for (std::size_t i = 0; i < streams_.size(); ++i) {
        const auto row = i / batches_;
        const auto offset = (i % batches_) * batch;
        auto& stream = streams_[i];
        const auto transition = modes[row];
        for (double& v : velocities.subspan(row * width_ + offset,
                                            std::min(batch, width_ - offset)))
            v = transition.apply(v, stream.next());
    }
}

} // namespace ATV::cpu::path::internal
