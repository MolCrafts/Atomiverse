#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/path/internal/pimd.h"
#include "atomiverse/cuda/path/internal/pimd_modes.cuh"
#include "atomiverse/cuda/path/pimd.h"
#include <cmath>
#include <stdexcept>

namespace ATV::cuda::path
{
Pimd::Pimd(int n_beads, double temperature, double dt, BigInt steps_per_block, std::uint64_t seed, double k_external)
    : beads_(n_beads), temperature_(temperature), dt_(dt), steps_(steps_per_block), seed_(seed), trap_(k_external)
{
    ATV::path::internal::validate_pimd(n_beads, temperature, dt, steps_per_block, k_external);
}
Pimd::~Pimd() = default;

void Pimd::set_units(std::string_view style)
{
    if (modes_)
        throw std::logic_error("Pimd: set the units before the first run");
    units_ = units::from_style(style);
}

void Pimd::run(cpu::Frame& frame, BigInt n_blocks)
{
    if (n_blocks < 1)
        throw std::invalid_argument("Pimd: n_blocks must be positive");
    const int n = frame.nlocal();
    const double mass = ATV::path::internal::pimd_mass(frame.span(kAtom_mass), n);
    const double spring = ATV::path::internal::pimd_spring(temperature_, beads_, mass, units_);
    const double effective = units_.kinetic_energy.scale() * mass;
    const double time = dt_ * steps_ * n_blocks;
    const int highest = beads_ / 2; // the stiffest normal mode of the ring
    const double link = 2 * std::sin(units::pi * highest / beads_);
    const double fastest = std::sqrt((trap_ + spring * link * link) / effective);
    if (!(spring > 0) || !std::isfinite(time) || !std::isfinite(time * fastest))
        throw std::invalid_argument("Pimd: invalid spring, frequency or elapsed time");
    if (!modes_)
    {
        modes_ = std::make_unique<internal::PimdModes>(frame, beads_, effective, units_.thermal_energy(temperature_),
                                                       spring, trap_, seed_);
        owner_ = &frame;
        mass_ = mass;
        spring_ = spring;
    }
    else if (owner_ != &frame || mass != mass_ || !modes_->matches(frame))
    {
        throw std::invalid_argument("Pimd: continue with the same Frame, atom order and masses");
    }
    modes_->advance(time);
    rg2_ = modes_->retrieve(frame);
}

double Pimd::free_particle_rg2_analytic() const
{
    return ATV::path::internal::free_rg2(beads_, temperature_, mass_, units_);
}
} // namespace ATV::cuda::path
