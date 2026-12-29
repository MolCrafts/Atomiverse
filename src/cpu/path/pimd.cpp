/// @file src/cpu/path/pimd.cpp
#include "atomiverse/cpu/path/pimd.h"

#include "atomiverse/core/path/internal/pimd.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <xsimd/xsimd.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/units.h"

namespace ATV::cpu::path
{

Pimd::Pimd(int n_beads, double temperature, double dt, BigInt steps_per_block, std::uint64_t seed, double k_external)
    : n_beads_(n_beads), temperature_(temperature), dt_(dt), steps_per_block_(steps_per_block), seed_(seed),
      k_external_(k_external)
{
    ATV::path::internal::validate_pimd(n_beads, temperature, dt, steps_per_block, k_external);
}

void Pimd::set_units(std::string_view style)
{
    if (built_)
        throw std::logic_error("Pimd: set the units before the first run");
    units_ = units::from_style(style);
}

void Pimd::set_local_pile(double tau_centroid)
{
    if (built_)
        throw std::logic_error("Pimd: set local PILE before run");
    if (!(tau_centroid > 0) || !std::isfinite(tau_centroid))
        throw std::invalid_argument("Pimd: tau_centroid must be finite and positive");
    tau_centroid_ = tau_centroid;
}

void Pimd::ensure_built_(cpu::Frame& frame)
{
    const auto n = frame.nlocal();
    const double mass = ATV::path::internal::pimd_mass(frame.span(kAtom_mass), n);
    const double spring = ATV::path::internal::pimd_spring(temperature_, n_beads_, mass, units_);
    if (!(spring > 0) || !std::isfinite(spring))
        throw std::invalid_argument("Pimd: spring must be finite and positive");
    const double modal_mass = units_.kinetic_energy.scale() * mass;
    const double thermal_energy = units_.thermal_energy(temperature_);
    const auto* const tags = std::as_const(frame).span(kAtom_tag).data();
    if (built_)
    {
        if (owner_ != &frame || static_cast<std::size_t>(n) != mode_tags_.size() || mass != mass_amu_ ||
            !std::equal(tags, tags + n, mode_tags_.data()))
            throw std::invalid_argument("Pimd: continue with the same Frame, atom order and masses");
        return;
    }
    owner_ = &frame;
    mass_amu_ = mass;
    k_spring_ = spring;
    mode_tags_.assign(tags, tags + n);
    modes_ =
        std::make_unique<internal::PimdModes>(frame, n_beads_, modal_mass, thermal_energy, spring, k_external_, seed_);
    if (tau_centroid_ != 0.0)
    {
        pile_ = std::make_unique<internal::LocalPile>(n_beads_, 3ULL * n, modal_mass, thermal_energy, spring, dt_,
                                                      tau_centroid_, seed_);
    }
    built_ = true;
}

void Pimd::collapse_centroid_(cpu::Frame& out)
{
    const int P = n_beads_;
    const int n = out.nlocal();
    // The orthonormal transform preserves the squared norm. Skip the
    // centroid row before small displacements round away in bead space.
    const auto q = std::as_const(*modes_).positions();
    // Only the constant column survives averaging over beads.
    const double scale = modes_->basis(0, 0);
    std::size_t offset = 0;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        auto axis = out.span(key);
        for (int i = 0; i < n; ++i)
            axis[i] = scale * q[offset++];
    }
    // Sum the non-centroid modes in lanes (1e-9 relative tolerance
    // for the squared radius of gyration in the harmonic regression).
    using Batch = xsimd::batch<double>;
    Batch squares(0.0);
    for (; offset + Batch::size <= q.size(); offset += Batch::size)
    {
        const auto values = Batch::load_unaligned(q.data() + offset);
        squares += values * values;
    }
    double sum = xsimd::reduce_add(squares);
    for (; offset < q.size(); ++offset)
        sum += q[offset] * q[offset];
    rg2_ = sum / (static_cast<double>(P) * n);
}

double Pimd::free_particle_rg2_analytic() const
{
    return ATV::path::internal::free_rg2(n_beads_, temperature_, mass_amu_, units_);
}

void Pimd::run(cpu::Frame& frame, BigInt n_blocks)
{
    if (n_blocks < 1)
        throw std::invalid_argument("Pimd::run: n_blocks must be ≥ 1");
    ensure_built_(frame);
    if (pile_)
    {
        const auto steps = steps_per_block_ * n_blocks;
        for (BigInt step = 0; step < steps; ++step)
        {
            pile_->half_step(modes_->velocities());
            modes_->advance(dt_);
            pile_->half_step(modes_->velocities());
        }
    }
    else
    {
        modes_->advance(dt_ * static_cast<double>(steps_per_block_) * static_cast<double>(n_blocks));
    }
    collapse_centroid_(frame);
}

} // namespace ATV::cpu::path
