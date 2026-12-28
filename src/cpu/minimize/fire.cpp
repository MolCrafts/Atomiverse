/// @file cpu/minimize/fire.cpp
/// @brief Bitzek FIRE 1.0 step; publishes ConvergenceMetrics (mirrors CG).
///        MPI-aware: owned-row loops + cross-rank reductions.

#include "atomiverse/cpu/minimize/fire.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/minimize/internal/step_parameters.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/minimize/global_reduce.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cpu/minimize/vector_loop.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ATV::cpu::minimizer
{

void FIRE::set_timestep(double dt0, std::optional<double> dt_max)
{
    ATV::minimizer::internal::require_fire_timestep(dt0, dt_max.value_or(10 * dt0));
    dt0_ = dt0;
    dt_max_ = dt_max;
}

void FIRE::set_acceleration(int n_min, double f_inc, double f_dec)
{
    ATV::minimizer::internal::require_fire_acceleration(n_min, f_inc, f_dec);
    n_min_ = n_min;
    f_inc_ = f_inc;
    f_dec_ = f_dec;
}

void FIRE::set_velocity_mixing(double alpha0, double f_alpha)
{
    ATV::minimizer::internal::require_fire_mixing(alpha0, f_alpha);
    alpha0_ = alpha0;
    f_alpha_ = f_alpha;
}

void FIRE::set_max_step(std::optional<double> max_step)
{
    ATV::minimizer::internal::require_max_step("FIRE", max_step);
    max_step_ = max_step;
}

void FIRE::build(const cpu::BuildContext& ctx)
{
    mobile_ = internal::mobile_count(ctx.frame, multi_rank_dd(ctx.runtime));
    const int dim = ctx.frame.nlocal() * 3;
    v_.assign(dim, 0.0);
    x_prev_.assign(dim, 0.0);
    dt_ = dt0_;
    alpha_ = alpha0_;
    n_pos_ = 0;
    step_ = 0;
    has_prev_ = false;
    x_prev_valid_ = false;
    last_generation_ = ~std::uint64_t{0};
    max_force_ = 0;
    energy_prev_ = 0;
    trace_.clear();
}

void FIRE::launch(const cpu::LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    const int* fixed = mobile_ ? f.span(internal::kAtomFixed).data() : nullptr;
    const int dim = n * 3;

    StorageReal* __restrict sp_x = f.span(kAtom_x);
    StorageReal* __restrict sp_y = f.span(kAtom_y);
    StorageReal* __restrict sp_z = f.span(kAtom_z);
    const AccReal* __restrict sp_fx = f.span(kAtom_fx);
    const AccReal* __restrict sp_fy = f.span(kAtom_fy);
    const AccReal* __restrict sp_fz = f.span(kAtom_fz);
    require_finite_forces(ctx, sp_fx, sp_fy, sp_fz);

    if (dim > static_cast<int>(v_.size()))
    {
        v_.resize(dim, 0.0);
        x_prev_.resize(dim, 0.0);
    }

    // Migration reshuffles local rows → inertial state is invalid.
    {
        const auto* dd = ctx.runtime.md.dd;
        const std::uint64_t gen = cpu::multi_rank_dd(ctx.runtime) ? dd->neighbor_generation : 0;
        if (gen != last_generation_)
        {
            if (last_generation_ != ~std::uint64_t{0})
            {
#pragma omp parallel for simd if (parallel : dim >= kParallelMinElements) schedule(static)
                for (int k = 0; k < dim; ++k)
                    v_[k] = 0.0;
                dt_ = dt0_;
                alpha_ = alpha0_;
                n_pos_ = 0;
                has_prev_ = false;
                x_prev_valid_ = false;
                ATV_DEBUG("[fire] migration detected (gen {}) — restart "
                          "inertial state",
                          gen);
            }
            last_generation_ = gen;
        }
    }

    // ── Convergence check ──────────────────────────────────────────────
    if (ctx.at(ATV::minimizer::Phase::convergence_check))
    {
        double sum_f2 = 0;
        double max_f2 = 0;
        force_norms_local(sp_fx, sp_fy, sp_fz, n, sum_f2, max_f2, fixed);
        const double local_max_force = std::sqrt(max_f2);

        const bool disp_valid = step_ > 0 && x_prev_valid_;
        double local_max_disp = 0;
        double sum_d2 = 0;
        if (disp_valid)
            displacement_norms_local(sp_x, sp_y, sp_z, x_prev_.data(), n, sum_d2, local_max_disp, fixed);

        double sums[3] = {sum_f2, sum_d2, static_cast<double>(mobile_.value_or(n))};
        global_sum(ctx, sums, 3);
        double maxs[2] = {local_max_force, local_max_disp};
        global_max(ctx, maxs, 2);

        const double n_global = std::max(sums[2], 1.0);
        max_force_ = maxs[0];
        const double rms_force = std::sqrt(sums[0] / (3 * n_global));
        const double max_disp = maxs[1];
        const double rms_disp = disp_valid ? std::sqrt(sums[1] / (3 * n_global)) : 0.0;
        const double energy_change = (!trace_.empty()) ? std::abs(f.meta.get(kEnergy) - energy_prev_) : 1e30;

        ATV::minimizer::OptRecord rec{};
        rec.step = step_;
        rec.energy = f.meta.get(kEnergy);
        rec.max_force = max_force_;
        rec.rms_force = rms_force;
        rec.max_displacement = max_disp;
        rec.rms_displacement = rms_disp;
        rec.energy_change = energy_change;
        trace_.push_back(rec);

        if (ConvergenceMetrics* m = ctx.runtime.loop.metrics)
        {
            m->energy = f.meta.get(kEnergy);
            m->max_force = max_force_;
            m->rms_force = rms_force;
            m->max_displacement = max_disp;
            m->rms_displacement = rms_disp;
            m->energy_change = energy_change;
            m->has_displacement = disp_valid;
        }

        ATV_INFO("[fire] step={} energy_eV={:.6f} max_force_eVA={:.6f} "
                 "rms_force_eVA={:.6f} max_disp_A={:.6e} dt={:.4f} alpha={:.4f}",
                 step_, f.meta.get(kEnergy), max_force_, rms_force, max_disp, dt_, alpha_);

        energy_prev_ = f.meta.get(kEnergy);
        return;
    }

    // ── Search direction = full FIRE 1.0 step (no line_search) ─────────
    if (!ctx.at(ATV::minimizer::Phase::search_direction))
        return;

    // Snapshot geometry for next displacement metrics (before we move).
    // On step 0 this is the pre-move frame; after force, metrics see post-move.
#pragma omp parallel for simd if (parallel : n >= kParallelMinElements) schedule(static)
    for (int i = 0; i < n; ++i)
    {
        if (fixed && fixed[i])
            continue;
        x_prev_[i * 3 + 0] = sp_x[i];
        x_prev_[i * 3 + 1] = sp_y[i];
        x_prev_[i * 3 + 2] = sp_z[i];
    }
    x_prev_valid_ = true;

    // P = F·v, |v|² and |F|² (global) in one pass, one collective.
    double p_local = 0;
    double v2 = 0;
    double f2 = 0;
    const double* __restrict v = v_.data();
#pragma omp parallel for simd schedule(static) reduction(+ : p_local, v2, f2) if (parallel : n >= kParallelMinElements)
    for (int i = 0; i < n; ++i)
    {
        if (fixed && fixed[i])
            continue;
        p_local += sp_fx[i] * v[i * 3 + 0] + sp_fy[i] * v[i * 3 + 1] + sp_fz[i] * v[i * 3 + 2];
        v2 += v[i * 3 + 0] * v[i * 3 + 0] + v[i * 3 + 1] * v[i * 3 + 1] + v[i * 3 + 2] * v[i * 3 + 2];
        f2 += sp_fx[i] * sp_fx[i] + sp_fy[i] * sp_fy[i] + sp_fz[i] * sp_fz[i];
    }
    double sums[3] = {p_local, v2, f2};
    global_sum(ctx, sums, 3);
    const double P = sums[0];
    const double v_norm = std::sqrt(std::max(sums[1], 0.0));
    const double f_norm = std::sqrt(std::max(sums[2], 0.0));

    // Bitzek: P>0 accelerate; P≤0 freeze. When |v|≈0 (first kick after F
    // appears, or cold start), P=0 is not a true uphill reverse — do not
    // shrink Δt (that would make the first physical steps vanish under eV/Å).
    constexpr double kVeps = 1e-30;
    if (P > 0.0 && v_norm > kVeps)
    {
        ++n_pos_;
        // Mix: v ← (1-α)v + α F̂ |v|
        if (f_norm > 1e-30)
        {
            const double scale = alpha_ * v_norm / f_norm;
#pragma omp parallel for simd if (parallel : n >= kParallelMinElements) schedule(static)
            for (int i = 0; i < n; ++i)
            {
                if (fixed && fixed[i])
                    continue;
                v_[i * 3 + 0] = (1.0 - alpha_) * v_[i * 3 + 0] + scale * sp_fx[i];
                v_[i * 3 + 1] = (1.0 - alpha_) * v_[i * 3 + 1] + scale * sp_fy[i];
                v_[i * 3 + 2] = (1.0 - alpha_) * v_[i * 3 + 2] + scale * sp_fz[i];
            }
        }
        if (n_pos_ > n_min_)
        {
            dt_ = std::min(dt_ * f_inc_, dt_max());
            alpha_ *= f_alpha_;
        }
    }
    else if (v_norm > kVeps)
    {
        // True uphill / reverse power: freeze, shrink Δt, reset α.
        n_pos_ = 0;
#pragma omp parallel for simd if (parallel : dim >= kParallelMinElements) schedule(static)
        for (int k = 0; k < dim; ++k)
            v_[k] = 0.0;
        dt_ *= f_dec_;
        alpha_ = alpha0_;
    }
    else
    {
        // |v|≈0: keep α, keep Δt; symplectic Euler below builds the first kick.
        n_pos_ = 0;
        alpha_ = alpha0_;
    }

    // Symplectic Euler, unit mass: v += dt F; Δx = dt v; clamp; x += Δx.
    const double cap = max_step_.value_or(std::numeric_limits<double>::infinity());
#pragma omp parallel for simd if (parallel : n >= kParallelMinElements) schedule(static)
    for (int i = 0; i < n; ++i)
    {
        if (fixed && fixed[i])
            continue;
        v_[i * 3 + 0] += dt_ * sp_fx[i];
        v_[i * 3 + 1] += dt_ * sp_fy[i];
        v_[i * 3 + 2] += dt_ * sp_fz[i];

        double dx = dt_ * v_[i * 3 + 0];
        double dy = dt_ * v_[i * 3 + 1];
        double dz = dt_ * v_[i * 3 + 2];
        const double dmag = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (dmag > cap)
        {
            const double s = cap / dmag;
            dx *= s;
            dy *= s;
            dz *= s;
        }
        sp_x[i] += dx;
        sp_y[i] += dy;
        sp_z[i] += dz;
    }

    has_prev_ = true;
    ++step_;
}

} // namespace ATV::cpu::minimizer
