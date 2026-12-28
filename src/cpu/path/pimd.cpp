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

namespace ATV {
namespace cpu {
namespace path {

Pimd::Pimd(int n_beads_, double temperature_, double dt_, int steps_per_block_,
           std::uint64_t seed_, double k_external_)
    : n_beads(n_beads_), temperature(temperature_), dt(dt_),
      steps_per_block(steps_per_block_), seed(seed_), k_external(k_external_) {
    ATV::path::internal::validate_pimd(n_beads, temperature, dt,
                                       steps_per_block, k_external);
}

void Pimd::set_local_pile(double tau_centroid) {
    if (built_)
        throw std::logic_error("Pimd: set local PILE before run");
    if (!(tau_centroid > 0) || !std::isfinite(tau_centroid))
        throw std::invalid_argument(
            "Pimd: tau_centroid must be finite and positive");
    tau_centroid_ = tau_centroid;
}

void Pimd::ensure_built_(cpu::Frame& frame) {
    ATV::path::internal::validate_pimd(n_beads, temperature, dt,
                                       steps_per_block, k_external);
    const auto n = frame.nlocal();
    const double mass =
        ATV::path::internal::pimd_mass(frame.span(kAtom_mass), n);
    const double spring =
        ATV::path::internal::pimd_spring(temperature, n_beads, mass, units);
    if (!(spring > 0) || !std::isfinite(spring))
        throw std::invalid_argument("Pimd: spring must be finite and positive");
    const double modal_mass = units.kinetic_energy.scale() * mass;
    const double thermal_energy = units.thermal_energy(temperature);
    const auto tags = std::as_const(frame).span(kAtom_tag).data();
    if (built_) {
        if (owner_ != &frame || static_cast<std::size_t>(n) != mode_tags_.size()
            || n_beads != n_beads_count() || mass != mass_amu_
            || spring != k_spring_ || k_external != trap_
            || (pile_
                && (dt != pile_->dt || seed != pile_->seed
                    || thermal_energy != pile_->thermal_energy
                    || modal_mass != pile_->mass))
            || !std::equal(tags, tags + n, mode_tags_.data()))
            throw std::invalid_argument("Pimd: continue with the same Frame, "
                                        "atom order and parameters");
        return;
    }
    owner_ = &frame;
    trap_ = k_external;
    mass_amu_ = mass;
    k_spring_ = spring;
    mode_tags_.assign(tags, tags + n);
    modes_ = std::make_unique<internal::PimdModes>(
        frame, n_beads, modal_mass, thermal_energy, spring, k_external, seed);
    if (tau_centroid_)
        pile_ = std::make_unique<internal::LocalPile>(
            n_beads, 3ULL * n, modal_mass, thermal_energy, spring, dt,
            tau_centroid_, seed);
    built_ = true;
}

void Pimd::collapse_centroid_(cpu::Frame& out) {
    const int P = n_beads_count();
    const int n = out.nlocal();
    // The orthonormal transform preserves the squared norm. Skip the
    // centroid row before small displacements round away in bead space.
    const auto& q = modes_->q;
    // Only the constant column survives averaging over beads.
    const double scale = modes_->basis(0, 0);
    std::size_t offset = 0;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
        auto axis = out.span(key);
        for (int i = 0; i < n; ++i)
            axis[i] = scale * q[offset++];
    }
    // Sum the non-centroid modes in lanes (1e-9 relative tolerance
    // for the squared radius of gyration in the harmonic regression).
    using Batch = xsimd::batch<double>;
    Batch squares(0.0);
    for (; offset + Batch::size <= q.size(); offset += Batch::size) {
        const auto values = Batch::load_unaligned(q.data() + offset);
        squares += values * values;
    }
    double sum = xsimd::reduce_add(squares);
    for (; offset < q.size(); ++offset)
        sum += q[offset] * q[offset];
    rg2_ = sum / (static_cast<double>(P) * n);
}

double Pimd::free_particle_rg2_analytic() const {
    return ATV::path::internal::free_rg2(n_beads, temperature, mass_amu_,
                                         units);
}

void Pimd::run(cpu::Frame& frame, int n_blocks) {
    if (n_blocks < 1)
        throw std::invalid_argument("Pimd::run: n_blocks must be ≥ 1");
    ensure_built_(frame);
    if (pile_) {
        const auto steps = static_cast<BigInt>(steps_per_block) * n_blocks;
        for (BigInt step = 0; step < steps; ++step) {
            pile_->half_step(modes_->v);
            modes_->advance(dt);
            pile_->half_step(modes_->v);
        }
    } else
        modes_->advance(dt * steps_per_block * n_blocks);
    collapse_centroid_(frame);
}

} // namespace path
} // namespace cpu
} // namespace ATV
