/// @file cpu/potentials/pair_dpd.cpp
#include "atomiverse/cpu/potentials/pair_dpd.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "atomiverse/core/dpd.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

namespace ATV {
namespace cpu {

PairDpd::PairDpd(double a, double gamma, double temperature, double cutoff,
                 double dt, std::uint64_t seed)
    : Pair(cutoff), a_default_(a), multi_(false), gamma_(gamma),
      temperature_(temperature), dt_(dt), seed_(seed) {
    if (!std::isfinite(a) || !std::isfinite(cutoff) || !std::isfinite(dt)
        || !std::isfinite(temperature) || !std::isfinite(gamma)
        || !(cutoff > 0.0) || !(dt > 0.0) || !(temperature > 0.0)
        || !(gamma >= 0.0))
        throw std::invalid_argument("PairDpd: invalid parameters");
    cutoff_sq_ = cutoff * cutoff;
}

PairDpd::PairDpd(std::vector<std::vector<double>> a_matrix, double gamma,
                 double temperature, double cutoff, double dt,
                 std::uint64_t seed)
    : Pair(cutoff), a_mat_(std::move(a_matrix)), multi_(true), gamma_(gamma),
      temperature_(temperature), dt_(dt), seed_(seed) {
    if (!std::isfinite(cutoff) || !std::isfinite(dt)
        || !std::isfinite(temperature) || !std::isfinite(gamma)
        || !(cutoff > 0.0) || !(dt > 0.0) || !(temperature > 0.0)
        || !(gamma >= 0.0))
        throw std::invalid_argument("PairDpd: invalid parameters");
    if (a_mat_.empty())
        throw std::invalid_argument("PairDpd: empty a_matrix");
    const std::size_t n = a_mat_.size();
    for (const auto& row : a_mat_)
        if (row.size() != n)
            throw std::invalid_argument("PairDpd: a_matrix must be square");
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            if (!std::isfinite(a_mat_[i][j]) || a_mat_[i][j] != a_mat_[j][i])
                throw std::invalid_argument(
                    "PairDpd: a_matrix must be finite and symmetric");
    cutoff_sq_ = cutoff * cutoff;
}

double PairDpd::a_of_(int ti, int tj) const {
    if (!multi_)
        return a_default_;
    if (ti < 0 || tj < 0 || static_cast<std::size_t>(ti) >= a_mat_.size()
        || static_cast<std::size_t>(tj) >= a_mat_.size())
        throw std::runtime_error("PairDpd: atom type out of a_matrix range");
    return a_mat_[static_cast<std::size_t>(ti)][static_cast<std::size_t>(tj)];
}

void PairDpd::compute(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    // LAMMPS pair dpd `sigma = sqrt(2 boltz T gamma)` in the run's units.
    const double sigma = std::sqrt(
        2.0 * gamma_ * ctx.runtime.units.boltzmann_constant() * temperature_);
    const double rc = pair_cutoff();
    const double inv_sqrt_dt = 1.0 / std::sqrt(dt_);
    // The single-amplitude form needs no force-field type; only the
    // per-type `a_matrix` form reads (and so requires) the column.
    const int* type = multi_ ? f.span(kAtom_type).data() : nullptr;
    const auto tags = f.span(kAtom_tag);

    // Pair virial, Voigt xx yy zz xy xz yz — Σ Δr ⊗ F^C, LAMMPS sign
    // (PairTermX::fvirial below).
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
    // LAMMPS `pair_style dpd` tallies the full fpair instead; that is the
    // instantaneous mechanical (Irving–Kirkwood) stress, which agrees with
    // this one on average and not term by term. The choice here is the one
    // that satisfies tr(σ) = −3V dE/dV for the energy this style writes,
    // pinned by tests/cpu/potentials/test_pair_dpd.cpp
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
    if (multi_)
        for (int i = 0; i < f.n_total(); ++i)
            (void)a_of_(type[i], type[i]);

    // F^R draws from a pair-seeded stream (seed, step, the two tags), never
    // from thread order, so a threaded run is as reproducible as the rest
    // of the chunk-owned walk.
    struct Kernel {
        const PairDpd* self;
        const int* type;
        const TagInt* tag;
        const StorageReal *vx, *vy, *vz;
        double rc_sq, rc, sigma, inv_sqrt_dt;
        std::uint64_t stream_step;

        double cutoff_sq() const { return rc_sq; }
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
                force =
                    pair.force(dot, self->gamma_, sigma, inv_sqrt_dt, theta);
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
                        cutoff_sq_,
                        rc,
                        sigma,
                        inv_sqrt_dt,
                        stream_step};
    loop_.run(ctx, kernel, "PairDpd").flush_to(ctx);
}

} // namespace cpu
} // namespace ATV
