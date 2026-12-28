/// @file cpu/potentials/pair_dpd.cpp
#include "atomiverse/cpu/potentials/pair_dpd.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/dpd.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

namespace ATV {
namespace cpu {

PairDpd::PairDpd(double a, double gamma, double temperature, double cutoff,
                 double dt, std::uint64_t seed)
    : Pair(cutoff), a_default_(a), gamma_(gamma), temperature_(temperature),
      single_point_scale_(potentials::internal::dpd_inv_sqrt_dt(dt)),
      inv_sqrt_dt_(single_point_scale_), seed_(seed) {
    potentials::internal::validate_dpd(a, gamma, temperature, cutoff);
}

PairDpd::PairDpd(std::vector<std::vector<double>> a_matrix, double gamma,
                 double temperature, double cutoff, double dt,
                 std::uint64_t seed)
    : PairDpd(0, gamma, temperature, cutoff, dt, seed) {
    potentials::internal::validate_dpd_matrix(a_matrix);
    a_mat_ = std::move(a_matrix);
}

void PairDpd::set_timestep(double dt) {
    inv_sqrt_dt_ = potentials::internal::dpd_inv_sqrt_dt(dt);
}

void PairDpd::compute(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    // Fluctuation-dissipation: σ = sqrt(2 k_B T γ) in the run's units.
    const double sigma = std::sqrt(
        2.0 * gamma_ * ctx.runtime.units.boltzmann_constant() * temperature_);
    const double rc = pair_cutoff();
    // The single-amplitude form needs no force-field type; only the
    // per-type `a_matrix` form reads (and so requires) the column.
    const int* type = a_mat_.empty() ? nullptr : f.span(kAtom_type).data();
    const auto tags = std::as_const(f).span(kAtom_tag);

    // Pair virial, Voigt xx yy zz xy xz yz — Σ Δr ⊗ F^C, positive under
    // repulsion (PairTermX::fvirial below).
    //
    // CONSERVATIVE FORCE ONLY, deliberately. F^D and F^R are thermostat
    // forces, not derivatives of the energy this style reports:
    //   * the DPD thermostat is built so the invariant measure is the Gibbs
    //     measure of the conservative potential alone (Español & Warren 1995),
    //     so the thermodynamic pressure a barostat must integrate is
    //     ρkT + (1/3V)⟨Σ r·F^C⟩ — both other terms average to zero at
    //     equilibrium (⟨r̂·v_ij⟩ = 0 by symmetry, ⟨θ⟩ = 0 by construction);
    //   * F^R ∝ 1/√dt, so its instantaneous r·F diverges as the timestep
    //     shrinks. Tallying it would feed unbounded, timestep-dependent noise
    //     into every pressure the engine reports.
    // Tallying the full pair force instead gives the instantaneous mechanical
    // (Irving–Kirkwood) stress, which agrees with this one on average and not
    // term by term. The choice here is the one that satisfies tr(σ) = −3V dE/dV
    // for the energy this style writes, pinned by
    // tests/cpu/potentials/test_pair_dpd.cpp
    // (`PairDpd.LaunchVirialExcludesDissipativeAndRandomForces`).
    // The stream index of THIS launch. `LaunchContext::step` is the only step
    // a Component sees once a Driver owns the loop, and nothing in the engine
    // calls `set_step` — so keying the stream on a stored member alone froze
    // every random force of a driven run at one draw. F^R is what injects the
    // energy F^D removes, so a frozen stream is a constant kick and the run
    // heats or cools monotonically instead of sampling `temperature_`.
    // `stream_origin_` only SHIFTS this, so a chunked run can continue the
    // stream its predecessor ended on (`set_step`).
    // Setup uses the preceding draw: at zero this is the reserved -1
    // stream, and live re-preparation repeats the last completed step.
    const std::uint64_t stream_step =
        static_cast<std::uint64_t>(stream_origin_)
        + static_cast<std::uint64_t>(ctx.step)
        - (ctx.runtime.exec.initializing_forces ? 1 : 0);

    // The per-type amplitude table throws on a type outside it; surface that
    // here, serially, rather than inside the threaded walk.
    if (type)
        for (int i = 0; i < f.n_total(); ++i)
            if (type[i] < 0
                || static_cast<std::size_t>(type[i]) >= a_mat_.size())
                throw std::runtime_error(
                    "PairDpd: atom type out of a_matrix range");

    // F^R draws from a pair-seeded stream (seed, step, the two tags), never
    // from thread order, so a threaded run is as reproducible as the rest
    // of the chunk-owned walk.
    struct Kernel {
        const PairDpd* self;
        const int* type;
        const TagInt* tag;
        const StorageReal *vx, *vy, *vz;
        double rc, sigma;
        std::uint64_t stream_step;

        double cutoff_sq() const { return rc * rc; }
        int row(int i) const { return i; }

        md::PairTermX operator()(int i, const md::PairSite& p,
                                 const md::PairChunk&) const {
            const int j = p.j;
            const double aij =
                type ? self->a_mat_[static_cast<std::size_t>(type[i])]
                                   [static_cast<std::size_t>(type[j])]
                     : self->a_default_;
            const potentials::internal::DpdPair pair{p.r2, rc, aij};
            if (pair.weight == 0)
                return {};
            double force = pair.conservative;
            if (self->gamma_ != 0) {
                const double dot = p.dx * (vx[i] - vx[j])
                                   + p.dy * (vy[i] - vy[j])
                                   + p.dz * (vz[i] - vz[j]);
                const double theta = potentials::internal::dpd_gaussian(
                    self->seed_, stream_step, tag[i], tag[j]);
                force = pair.force(dot, self->gamma_, sigma, self->inv_sqrt_dt_,
                                   theta);
            }
            return {.fpair = force,
                    .energy = pair.energy,
                    .fvirial = pair.conservative};
        }
    };
    const Kernel kernel{this,
                        type,
                        tags.data(),
                        f.span(kAtom_vx).data(),
                        f.span(kAtom_vy).data(),
                        f.span(kAtom_vz).data(),
                        rc,
                        sigma,
                        stream_step};
    loop_.run(ctx, kernel, "PairDpd").flush_to(ctx);
}

} // namespace cpu
} // namespace ATV
