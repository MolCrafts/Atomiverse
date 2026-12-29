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

namespace ATV::cpu
{

PairDpd::PairDpd(double a, double gamma, double temperature, double cutoff, double dt, std::uint64_t seed)
    : Pair(cutoff), a_default_(a), gamma_(gamma), temperature_(temperature),
      single_point_scale_(potentials::internal::dpd_inv_sqrt_dt(dt)), inv_sqrt_dt_(single_point_scale_), seed_(seed)
{
    potentials::internal::validate_dpd(a, gamma, temperature, cutoff);
}

PairDpd::PairDpd(std::vector<std::vector<double>> a_matrix, double gamma, double temperature, double cutoff, double dt,
                 std::uint64_t seed)
    : PairDpd(0, gamma, temperature, cutoff, dt, seed)
{
    potentials::internal::validate_dpd_matrix(a_matrix);
    a_mat_ = std::move(a_matrix);
}

void PairDpd::set_timestep(double dt) { inv_sqrt_dt_ = potentials::internal::dpd_inv_sqrt_dt(dt); }

void PairDpd::compute(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    // Fluctuation-dissipation: σ = sqrt(2 k_B T γ) in the run's units.
    const double sigma = std::sqrt(2.0 * gamma_ * ctx.runtime.units.boltzmann_constant() * temperature_);
    const double rc = pair_cutoff();
    // The single-amplitude form needs no force-field type; only the
    // per-type `a_matrix` form reads (and so requires) the column.
    const int* type = a_mat_.empty() ? nullptr : f.span(kAtom_type).data();
    const auto tags = std::as_const(f).span(kAtom_tag);

    // Pair virial, Voigt xx yy zz xy xz yz — Σ Δr ⊗ F^C, positive under
    // repulsion (PairTermX::fvirial below).
    //
    // Conservative force only: F^D and F^R are thermostat forces, not derivatives of the energy that
    // this style reports. The invariant measure of the DPD thermostat is the Gibbs measure of the
    // conservative potential (Español & Warren 1995), so the thermodynamic pressure is
    // ρkT + (1/3V)⟨Σ r·F^C⟩: both other terms average to zero at equilibrium. The instantaneous r·F^R
    // also diverges as 1/√dt. With this choice tr(σ) = −3V dE/dV for the energy written here.
    //
    // The stream index of this launch follows `LaunchContext::step`, so every step has its own random
    // forces. `stream_origin_` shifts it, so that a chunked run continues the stream of its
    // predecessor (`set_step`). Setup uses the preceding draw: at zero this is the reserved -1
    // stream, and a repeated setup repeats the last completed step.
    const std::uint64_t stream_step = static_cast<std::uint64_t>(stream_origin_) +
                                      static_cast<std::uint64_t>(ctx.step) -
                                      (ctx.runtime.exec.initializing_forces ? 1 : 0);

    // The per-type amplitude table throws on a type outside it; surface that
    // here, serially, rather than inside the threaded walk.
    if (type)
    {
        for (int i = 0; i < f.n_total(); ++i)
        {
            if (type[i] < 0 || static_cast<std::size_t>(type[i]) >= a_mat_.size())
                throw std::runtime_error("PairDpd: atom type out of a_matrix range");
        }
    }

    // F^R draws from a pair-seeded stream (seed, step, the two tags), never
    // from thread order, so a threaded run is as reproducible as the rest
    // of the chunk-owned walk.
    struct Kernel
    {
        const PairDpd* self;
        const int* type;
        const TagInt* tag;
        const StorageReal *vx, *vy, *vz;
        double rc, sigma;
        std::uint64_t stream_step;

        [[nodiscard]] double cutoff_sq() const { return rc * rc; }
        [[nodiscard]] int row(int i) const { return i; }

        md::PairTermX operator()(int i, const md::PairSite& p, const md::PairChunk& /*unused*/) const
        {
            const int j = p.j;
            const double aij = type ? self->a_mat_[static_cast<std::size_t>(type[i])][static_cast<std::size_t>(type[j])]
                                    : self->a_default_;
            const potentials::internal::DpdPair pair{p.r2, rc, aij};
            if (pair.weight == 0)
                return {};
            double force = pair.conservative;
            if (self->gamma_ != 0)
            {
                const double dot = p.dx * (vx[i] - vx[j]) + p.dy * (vy[i] - vy[j]) + p.dz * (vz[i] - vz[j]);
                const double theta = potentials::internal::dpd_gaussian(self->seed_, stream_step, tag[i], tag[j]);
                force = pair.force(dot, self->gamma_, sigma, self->inv_sqrt_dt_, theta);
            }
            return {.fpair = force, .energy = pair.energy, .fvirial = pair.conservative};
        }
    };
    const Kernel kernel{
        this, type,  tags.data(), f.span(kAtom_vx).data(), f.span(kAtom_vy).data(), f.span(kAtom_vz).data(),
        rc,   sigma, stream_step};
    loop_.run(ctx, kernel, "PairDpd").flush_to(ctx);
}

} // namespace ATV::cpu
