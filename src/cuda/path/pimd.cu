#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/path/internal/pimd.h"
#include "atomiverse/cuda/path/internal/pimd_modes.cuh"
#include "atomiverse/cuda/path/pimd.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::cuda::path {
Pimd::Pimd(int beads, double temperature, double dt, int steps,
           std::uint64_t seed, double trap)
    : beads_(beads), temperature_(temperature), dt_(dt), steps_(steps),
      seed_(seed), trap_(trap) {
    ATV::path::internal::validate_pimd(beads, temperature, dt, steps, trap);
}
Pimd::~Pimd() = default;

void Pimd::run(cpu::Frame& frame, int n_blocks) {
    if (n_blocks < 1)
        throw std::invalid_argument("Pimd: n_blocks must be positive");
    const int n = frame.nlocal();
    if (n <= 0)
        throw std::invalid_argument("Pimd: supply at least one atom");
    const auto masses = frame.span(kAtom_mass);
    const double mass = masses[0];
    if (!(mass > 0) || !std::isfinite(mass)
        || !std::all_of(masses.begin(), masses.begin() + n,
                        [mass](double m) { return m == mass; }))
        throw std::invalid_argument(
            "Pimd: supply equal finite positive atom masses");
    const double spring =
        ATV::path::internal::pimd_spring(temperature_, beads_, mass, units);
    const double effective = units.kinetic_energy.scale() * mass;
    const double time = dt_ * steps_ * n_blocks;
    const double link = 2 * std::sin(units::pi * (beads_ / 2) / beads_);
    const double fastest =
        std::sqrt((trap_ + spring * link * link) / effective);
    if (!(spring > 0) || !std::isfinite(time) || !std::isfinite(time * fastest))
        throw std::invalid_argument(
            "Pimd: invalid spring, frequency or elapsed time");
    if (!modes_) {
        modes_ = std::make_unique<internal::PimdModes>(
            frame, beads_, effective, units.thermal_energy(temperature_),
            spring, trap_, seed_);
        owner_ = &frame;
        mass_ = mass;
        spring_ = spring;
    } else if (owner_ != &frame || mass != mass_ || spring != spring_
               || modes_->tags.size() != static_cast<std::size_t>(n)
               || !std::equal(modes_->tags.begin(), modes_->tags.end(),
                              frame.span(kAtom_tag).begin()))
        throw std::invalid_argument(
            "Pimd: continue with the same Frame, atom order and parameters");
    modes_->advance(time);
    rg2_ = modes_->retrieve(frame);
}

double Pimd::free_particle_rg2_analytic() const {
    return ATV::path::internal::free_rg2(beads_, temperature_, mass_, units);
}
} // namespace ATV::cuda::path
