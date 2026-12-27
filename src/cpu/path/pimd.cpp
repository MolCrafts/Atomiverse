/// @file src/cpu/path/pimd.cpp
#include "atomiverse/cpu/path/pimd.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <xsimd/xsimd.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"

#include <random>

namespace ATV {
namespace cpu {
namespace path {

namespace {

/// @brief External isotropic harmonic trap F = −k r (about origin).
class HarmonicTrap : public Component {
  public:
    explicit HarmonicTrap(double k_ev_per_a2) : k_(k_ev_per_a2) {
        if (!(k_ev_per_a2 >= 0.0))
            throw std::invalid_argument("HarmonicTrap: k must be ≥ 0");
    }
    std::string name() const override { return "harmonic_trap"; }
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::force, +10)};
    }
    void launch(const LaunchContext& ctx) override {
        if (!(k_ > 0.0))
            return;
        auto& f = ctx.frame;
        const int n = f.nlocal();
        const auto x = f.span(kAtom_x);
        const auto y = f.span(kAtom_y);
        const auto z = f.span(kAtom_z);
        auto fx = f.span(kAtom_fx);
        auto fy = f.span(kAtom_fy);
        auto fz = f.span(kAtom_fz);
        for (int i = 0; i < n; ++i) {
            fx[i] += -k_ * x[i];
            fy[i] += -k_ * y[i];
            fz[i] += -k_ * z[i];
        }
    }

  private:
    double k_;
};

} // namespace

/// @brief Draw thermal velocities onto a bead Frame (no COM wipe for N=1).
static void seed_bead_velocity_(cpu::Frame& f, double temperature_K,
                                unsigned seed, const units::UnitSystem& u) {
    const int n = f.nlocal();
    if (n <= 0)
        return;
    std::mt19937 rng(seed);
    std::normal_distribution<double> g(0.0, 1.0);
    auto vx = f.span(kAtom_vx);
    auto vy = f.span(kAtom_vy);
    auto vz = f.span(kAtom_vz);
    const auto mass = f.span(kAtom_mass);
    const double kT = u.boltzmann_constant() * temperature_K;
    for (int i = 0; i < n; ++i) {
        const double m = static_cast<double>(mass[i]);
        const double sig = std::sqrt(kT / (u.kinetic_energy.scale() * m));
        vx[i] = sig * g(rng);
        vy[i] = sig * g(rng);
        vz[i] = sig * g(rng);
    }
    if (n >= 2) {
        // Remove COM velocity (multi-atom hosts).
        double px = 0, py = 0, pz = 0, M = 0;
        for (int i = 0; i < n; ++i) {
            const double m = static_cast<double>(mass[i]);
            px += m * vx[i];
            py += m * vy[i];
            pz += m * vz[i];
            M += m;
        }
        const double invM = 1.0 / M;
        for (int i = 0; i < n; ++i) {
            vx[i] -= px * invM;
            vy[i] -= py * invM;
            vz[i] -= pz * invM;
        }
    }
}

double Pimd::compute_k_spring_(double temperature_K, int n_beads,
                               double mass_amu, const units::UnitSystem& u) {
    // ℏ = hplanck / 2π. m_eff = mvv2e * m. β = 1/(boltz T), run's units.
    const double hbar = u.planck_constant() / (2.0 * units::pi);
    const double kT = u.boltzmann_constant() * temperature_K;
    const double beta = 1.0 / kT;
    const double m_eff = u.kinetic_energy.scale() * mass_amu;
    const double beta_hbar = beta * hbar;
    return m_eff * static_cast<double>(n_beads) / (beta_hbar * beta_hbar);
}

Pimd::Pimd(int n_beads_, double temperature_, double dt_, int steps_per_block_,
           std::uint64_t seed_, double k_external_)
    : n_beads(n_beads_), temperature(temperature_), dt(dt_),
      steps_per_block(steps_per_block_), seed(seed_), k_external(k_external_) {
    validate_();
}

void Pimd::validate_() const {
    if (n_beads < 2)
        throw std::invalid_argument("Pimd: n_beads must be ≥ 2");
    if (!(temperature > 0.0) || !std::isfinite(temperature))
        throw std::invalid_argument("Pimd: temperature must be > 0");
    if (!(dt > 0.0) || !std::isfinite(dt))
        throw std::invalid_argument("Pimd: dt must be > 0");
    if (steps_per_block < 1)
        throw std::invalid_argument("Pimd: steps_per_block must be ≥ 1");
    if (!(k_external >= 0.0) || !std::isfinite(k_external))
        throw std::invalid_argument("Pimd: k_external must be ≥ 0");
}

void Pimd::set_program_builder(ProgramBuilder builder, void* user) {
    if (built_)
        throw std::logic_error("Pimd: set the builder before run");
    if (builder && tau_centroid_)
        throw std::invalid_argument("Pimd: PILE requires exact harmonic modes");
    builder_ = builder;
    builder_user_ = user;
}

void Pimd::set_local_pile(double tau_centroid) {
    if (built_)
        throw std::logic_error("Pimd: set local PILE before run");
    if (builder_)
        throw std::invalid_argument("Pimd: PILE requires exact harmonic modes");
    if (!(tau_centroid > 0) || !std::isfinite(tau_centroid))
        throw std::invalid_argument(
            "Pimd: tau_centroid must be finite and positive");
    tau_centroid_ = tau_centroid;
}

void Pimd::ensure_built_(cpu::Frame& frame) {
    validate_();
    const auto n = frame.nlocal();
    if (n <= 0)
        throw std::invalid_argument("Pimd: supply at least one atom");
    const auto masses = frame.span(kAtom_mass);
    const double mass = masses[0];
    for (int i = 0; i < n; ++i)
        if (!(mass > 0) || !std::isfinite(mass) || masses[i] != mass)
            throw std::invalid_argument(
                "Pimd: supply equal finite positive atom masses");
    const double spring = compute_k_spring_(temperature, n_beads, mass, units);
    if (!(spring > 0) || !std::isfinite(spring))
        throw std::invalid_argument("Pimd: spring must be finite and positive");
    const auto tags = frame.span(kAtom_tag).data();
    if (built_) {
        const auto count =
            modes_ ? mode_tags_.size() : band_->frame(0).nlocal();
        const auto original =
            modes_ ? mode_tags_.data() : band_->frame(0).span(kAtom_tag).data();
        if (owner_ != &frame || static_cast<std::size_t>(n) != count
            || n_beads != n_beads_count() || mass != mass_amu_
            || spring != k_spring_ || k_external != trap_
            || (pile_
                && (dt != pile_->dt || seed != pile_->seed
                    || units.thermal_energy(temperature)
                           != pile_->thermal_energy
                    || units.kinetic_energy.scale() * mass != pile_->mass))
            || !std::equal(tags, tags + n, original))
            throw std::invalid_argument("Pimd: continue with the same Frame, "
                                        "atom order and parameters");
        return;
    }
    owner_ = &frame;
    trap_ = k_external;
    mass_amu_ = mass;
    k_spring_ = spring;
    if (!builder_) {
        mode_tags_.assign(tags, tags + n);
        modes_ = std::make_unique<internal::PimdModes>(
            frame, n_beads, units.kinetic_energy.scale() * mass,
            units.thermal_energy(temperature), spring, k_external, seed);
        if (tau_centroid_)
            pile_ = std::make_unique<internal::LocalPile>(
                n_beads, 3ULL * n, units.kinetic_energy.scale() * mass,
                units.thermal_energy(temperature), spring, dt, tau_centroid_,
                seed);
        built_ = true;
        return;
    }
    std::vector<double> bead_ids(n_beads);
    std::iota(bead_ids.begin(), bead_ids.end(), 0.);
    IdentityReplication expansion(std::move(bead_ids));
    band_ = std::make_unique<ReplicaSet>(frame, expansion);
    const int P = band_->size();
    programs_.clear();
    springs_.clear();
    programs_.reserve(static_cast<std::size_t>(P));
    springs_.reserve(static_cast<std::size_t>(P));

    for (int s = 0; s < P; ++s) {
        auto spring =
            std::make_unique<RingPolymerSpring>(band_.get(), s, k_spring_);
        springs_.push_back(std::move(spring));
    }
    for (int s = 0; s < P; ++s) {
        auto md = std::make_unique<cpu::md::MD>();
        md->set_units(units.name());
        md->set_integrator(cpu::md::VelocityVerlet{dt});
        if (k_external > 0.0)
            md->on(ATV::md::Phase::force).add(HarmonicTrap{k_external});
        // Spring after optional trap / user forces (borrow springs_[s]).
        md->on(ATV::md::Phase::force)
            .add_ref(*springs_[static_cast<std::size_t>(s)]);
        builder_(*md, s, builder_user_);
        // A replica run is one bead block: its end-of-run summary would print
        // once per replica per bead block. (The summary's reduction is over the
        // driver's domain communicator, so recording here would be safe.)
        md->enable_profiling(ProfileLevel::off);
        md->build();
        // Seed Maxwell–Boltzmann velocities on the replica Frame.
        // InitVelocity always subtracts COM velocity; for nlocal==1 that
        // zeros v entirely — seed without COM removal in that case.
        seed_bead_velocity_(band_->frame(s), temperature,
                            static_cast<unsigned>(seed ^ (s + 1u)), units);
        programs_.push_back(std::move(md));
    }
    built_ = true;
}

void Pimd::propagate_() {
    const int P = band_->size();
    for (int s = 0; s < P; ++s)
        programs_[static_cast<std::size_t>(s)]->run(band_->frame(s),
                                                    steps_per_block);
}

void Pimd::collapse_centroid_(cpu::Frame& out) {
    const int P = n_beads_count();
    const int n = out.nlocal();
    if (modes_) {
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
        return;
    }

    auto ox = out.span(kAtom_x);
    auto oy = out.span(kAtom_y);
    auto oz = out.span(kAtom_z);
    for (int i = 0; i < n; ++i) {
        ox[i] = 0;
        oy[i] = 0;
        oz[i] = 0;
    }
    for (int s = 0; s < P; ++s) {
        const auto& f = band_->frame(s);
        const auto x = f.span(kAtom_x);
        const auto y = f.span(kAtom_y);
        const auto z = f.span(kAtom_z);
        for (int i = 0; i < n; ++i) {
            ox[i] += x[i];
            oy[i] += y[i];
            oz[i] += z[i];
        }
    }
    const double invP = 1.0 / static_cast<double>(P);
    for (int i = 0; i < n; ++i) {
        ox[i] *= invP;
        oy[i] *= invP;
        oz[i] *= invP;
    }

    // Custom Verlet programs evolve the beads directly.
    double acc = 0;
    for (int s = 0; s < P; ++s) {
        const auto& f = band_->frame(s);
        const auto x = f.span(kAtom_x);
        const auto y = f.span(kAtom_y);
        const auto z = f.span(kAtom_z);
        for (int i = 0; i < n; ++i) {
            const double dx = x[i] - ox[i];
            const double dy = y[i] - oy[i];
            const double dz = z[i] - oz[i];
            acc += dx * dx + dy * dy + dz * dz;
        }
    }
    rg2_ = acc / (static_cast<double>(P) * n);
}

double Pimd::free_particle_rg2_analytic() const {
    // 3D free ring polymer (single particle):
    // ⟨R_g²⟩ = (ℏ² β / (4 m_eff)) (1 − 1/P²), run's units.
    // Ref: Tuckerman, Statistical Mechanics; Chandler & Wolynes (1981).
    const double hbar = units.planck_constant() / (2.0 * units::pi);
    const double kT = units.boltzmann_constant() * temperature;
    const double beta = 1.0 / kT;
    const double m_eff = units.kinetic_energy.scale() * mass_amu_;
    const double P = static_cast<double>(n_beads);
    return (hbar * hbar * beta / (4.0 * m_eff)) * (1.0 - 1.0 / (P * P));
}

void Pimd::run(cpu::Frame& frame, int n_blocks) {
    if (n_blocks < 1)
        throw std::invalid_argument("Pimd::run: n_blocks must be ≥ 1");
    ensure_built_(frame);
    if (pile_) {
        const auto steps =
            static_cast<std::int64_t>(steps_per_block) * n_blocks;
        for (std::int64_t step = 0; step < steps; ++step) {
            pile_->half_step(modes_->v);
            modes_->advance(dt);
            pile_->half_step(modes_->v);
        }
    } else if (modes_)
        modes_->advance(dt * steps_per_block * n_blocks);
    else
        for (int b = 0; b < n_blocks; ++b)
            propagate_();
    collapse_centroid_(frame);
}

} // namespace path
} // namespace cpu
} // namespace ATV
