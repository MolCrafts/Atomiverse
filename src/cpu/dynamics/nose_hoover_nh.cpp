/// @file cpu/dynamics/nose_hoover_nh.cpp
/// @brief LAMMPS FixNH with a barostat: fix npt (thermostat on) or fix nph.
/// Initial kinetic-energy setup follows LAMMPS src/fix_nh.cpp,
/// e8c4c278a8599165a0321ebfcb4e4046ef79ad79 (setup, initial_integrate, remap).
/// Copyright (2003) Sandia Corporation. GPL-2.0-only.

#include "atomiverse/cpu/dynamics/nose_hoover_nh.h"

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/dynamics/distance_constraints.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

namespace ATV {
namespace cpu {
namespace md {

NoseHooverNH::NoseHooverNH(double T_target, double tau_T, double P_target,
                           double tau_P, double dt, double drag, int mtchain,
                           int mpchain, std::array<bool, 3> couple_axis,
                           double T_stop)
    : T_target_(T_target),
      // `T_stop` defaults to the -1 sentinel meaning "no ramp" — fold it
      // to `T_target` so `compute_temp_target` sees `T_start == T_stop`
      // and the linear interpolation degenerates to the constant
      // setpoint. This mirrors LAMMPS `fix_nh.cpp` ctor line
      // `t_target = t_start` when only one temperature is given.
      T_stop_(T_stop < 0.0 ? T_target : T_stop), tau_T_(tau_T),
      thermostat_(tau_T > 0.0), barostat_(tau_P > 0.0), P_target_(P_target),
      tau_P_(tau_P), dt_(dt), drag_(drag), mtchain_(mtchain), mpchain_(mpchain),
      couple_axis_(couple_axis) {
    // LAMMPS `fix nvt` is FixNH with `pstat_flag = 0`: no barostat axis and
    // no barostat chain.
    if (!barostat_) {
        couple_axis_ = {false, false, false};
        mpchain_ = 0;
    }
    // `pdim` = number of barostatted axes (LAMMPS `fix_nh.cpp`
    // `pdim = p_flag[0] + p_flag[1] + p_flag[2]`).
    pdim_ = (couple_axis_[0] ? 1 : 0) + (couple_axis_[1] ? 1 : 0)
            + (couple_axis_[2] ? 1 : 0);
    // LAMMPS sets `pstat_flag` only when some `p_flag` is set. With no
    // barostatted axis the cell is fixed: take the NVT path, which drifts
    // without rewriting the identical cell (a rewrite bumps the box revision
    // and rebuilds everything keyed to it, such as k-space coefficients).
    if (pdim_ == 0) {
        barostat_ = false;
        mpchain_ = 0;
    }
    if (mtchain_ < 1 || mpchain_ < 0)
        throw std::invalid_argument("NPT requires tchain >= 1 and pchain >= 0");
    if (tau_T_ < 0.0)
        throw std::invalid_argument(
            "NoseHooverNH: tau_T must be positive (fix npt, fix nvt) or 0 "
            "(fix nph)");
    if (tau_P_ < 0.0)
        throw std::invalid_argument(
            "NoseHooverNH: tau_P must be positive (fix npt, fix nph) or 0 "
            "(fix nvt)");
    if (!thermostat_ && !barostat_)
        throw std::invalid_argument(
            "NoseHooverNH: tau_T = tau_P = 0 is fix nve; use VelocityVerlet");
    if (!thermostat_ && T_stop >= 0.0)
        throw std::invalid_argument(
            "NoseHooverNH: a temperature ramp (T_stop) needs a thermostat "
            "(tau_T > 0)");
    T_live_ = T_target_;
}

/// @see LAMMPS `FixNH::setup()` (`src/fix_nh.cpp`) — the barostat /
///      thermostat mass initialisation (`eta_mass`, `omega_mass`,
///      `etap_mass`).
void NoseHooverNH::build(const cpu::BuildContext& ctx) {
    // Driver publishes the constraint-aware global DOF count before build.
    n_dof_ = ctx.runtime.md.n_dof_global;
    // MTK denominators use the global atom count, independent of
    // constraints. Every rank on cart_comm joins the collective, including
    // ranks that own no atoms.
    long long N = ctx.frame.nlocal();
#ifdef ATV_HAS_MPI
    if (ctx.runtime.mpi_size > 1 && ctx.runtime.md.dd
        && ctx.runtime.md.dd->cart_comm != MPI_COMM_NULL) {
        const long long n_local = ctx.frame.nlocal();
        MPI_Allreduce(&n_local, &N, 1, MPI_LONG_LONG, MPI_SUM,
                      ctx.runtime.md.dd->cart_comm);
    }
#endif
    n_atoms_global_ = N;
    reference_volume_ = ctx.frame.box.volume();
    boltz_ = ctx.runtime.units.boltzmann_constant();
    nktv2p_ = ctx.runtime.units.pressure.scale();
    // FixNH::setup: without a thermostat the masses use t0, set once from
    // ptemp or the current temperature and kept across runs.
    if (!thermostat_ && t0_ == 0.0) {
        t0_ = T_target_;
        if (t0_ <= 0.0) {
            t0_ = 2.0
                  * compute_global_KE(ctx.runtime, ctx.frame, owned_count(ctx))
                  / (static_cast<double>(n_dof_) * boltz_);
            if (!(t0_ >= 1e-6))
                throw std::runtime_error(
                    "NoseHooverNH: current temperature too close to zero; "
                    "give T_target as the barostat reference temperature "
                    "(LAMMPS ptemp)");
        }
    }
    kT_ = boltz_ * (thermostat_ ? T_target_ : t0_);

    // Standard MTK masses (Tuckerman 2006 §III).
    //   Q_t[0] = N_f kT tau_T^2 drives the full KE reservoir;
    //   Q_t[k] = kT tau_T^2  for k >= 1  thermostats the previous link.
    Q_t_.assign(static_cast<std::size_t>(mtchain_), 0.0);
    Q_b_.assign(static_cast<std::size_t>(mpchain_), 0.0);
    eta_t_.assign(static_cast<std::size_t>(mtchain_), 0.0);
    eta_t_dot_.assign(static_cast<std::size_t>(mtchain_), 0.0);
    eta_b_.assign(static_cast<std::size_t>(mpchain_), 0.0);
    eta_b_dot_.assign(static_cast<std::size_t>(mpchain_), 0.0);

    const double tau_T2 = tau_T_ * tau_T_;
    const double tau_P2 = tau_P_ * tau_P_;
    Q_t_[0] = static_cast<double>(n_dof_) * kT_ * tau_T2;
    for (int k = 1; k < mtchain_; ++k)
        Q_t_[static_cast<std::size_t>(k)] = kT_ * tau_T2;
    eta_t_dotdot_.assign(mtchain_, thermostat_ ? -1.0 / tau_T2 : 0.0);
    eta_b_dotdot_.assign(mpchain_, barostat_ ? -1.0 / tau_P2 : 0.0);
    eps_dot_.fill(0.0);
    if (mpchain_ > 0)
        Q_b_[0] = kT_ * tau_P2; // baro-NHC driven by eps_dot KE
    for (int k = 1; k < mpchain_; ++k)
        Q_b_[static_cast<std::size_t>(k)] = kT_ * tau_P2;

    // FixNH::setup assigns (natoms + 1) kT / p_freq² to each axis.
    axis_mass_ = barostat_ ? ((static_cast<double>(N) + 1.0) * kT_)
                                 / ((1.0 / tau_P_) * (1.0 / tau_P_))
                           : 0.0;

    // LAMMPS-style empirical drag on *every* chain link of the backward
    // sweep. Matches `FixNH::nhc_temp_integrate` (`src/fix_nh.cpp`):
    //
    //     tdrag_factor = 1 - drag * update->dt * t_freq / nc_tchain
    //                  = 1 - drag * dt / tau_T   (with nc_tchain=1)
    //
    // and is multiplied into each `eta_dot[ich]` for `ich = mtchain-1 .. 0`
    // after the accelerated-then-exp-scaled update. An early Atomiverse
    // version applied `tdrag_factor` only to the innermost link with
    // `half_dt`, which was ~6x weaker damping (fewer links × half the
    // magnitude) and let chain oscillations ring on stiff-bond systems
    // (amorphous PE Stage 2) until atoms overlapped. LAMMPS's per-link
    // drag kills that mode.
    tdrag_factor_ = thermostat_ ? 1.0 - drag_ * dt_ / tau_T_ : 1.0;
    pdrag_factor_ = barostat_ ? 1.0 - drag_ * dt_ / tau_P_ : 1.0;

    // Initial KE at equipartition — used in step 0's first NHC update
    // before any velocity update has produced a real KE_global_.
    KE_global_ = 0.5 * static_cast<double>(n_dof_) * kT_;
}

/// @see LAMMPS `FixNH::compute_temp_target()` (`src/fix_nh.cpp`):
///
///     double delta = update->ntimestep - update->beginstep;
///     if (delta != 0.0) delta /= update->endstep - update->beginstep;
///     t_target = t_start + delta * (t_stop - t_start);
///
/// Atomiverse uses the cumulative MD step index (`LaunchContext::step`,
/// continuous across chunked `run()` calls) for `ntimestep`, and the
/// `[nfirst_, nlast_]` span supplied by `set_run_span()` for
/// `beginstep`/`endstep`. `delta` is clamped to `[0,1]` so stepping
/// past `nlast_` (e.g. an over-long final `run()` chunk) holds the
/// setpoint at `T_stop_` instead of extrapolating. With the default
/// span (`nlast_ <= nfirst_`) or `T_stop_ == T_target_`, the live
/// setpoint stays at `T_target_` — the no-ramp default.
void NoseHooverNH::compute_temp_target(BigInt step) {
    T_live_ = ATV::md::ramp_target(T_target_, T_stop_, step, nfirst_, nlast_);
    kT_ = boltz_ * T_live_;
}

double NoseHooverNH::compute_global_KE(cpu::Context& runtime,
                                       const cpu::Frame& f, int n) const {
    const StorageReal* __restrict sp_mass = f.span(kAtom_mass);
    const StorageReal* __restrict sp_vx = f.span(kAtom_vx);
    const StorageReal* __restrict sp_vy = f.span(kAtom_vy);
    const StorageReal* __restrict sp_vz = f.span(kAtom_vz);
    double ke_local = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : ke_local)
    for (int i = 0; i < n; ++i) {
        const double v2 =
            sp_vx[i] * sp_vx[i] + sp_vy[i] * sp_vy[i] + sp_vz[i] * sp_vz[i];
        ke_local += sp_mass[i] * v2;
    }
    ke_local = .5 * runtime.units.kinetic_energy(ke_local);

    double ke = ke_local;
#ifdef ATV_HAS_MPI
    if (runtime.mpi_size > 1 && runtime.md.dd
        && runtime.md.dd->cart_comm != MPI_COMM_NULL) {
        MPI_Allreduce(&ke_local, &ke, 1, MPI_DOUBLE, MPI_SUM,
                      runtime.md.dd->cart_comm);
    }
#endif
    return ke;
}

/// @see The per-axis analogue of `compute_global_KE` — `KE_α = ½Σ m·v_α²`
///      for the anisotropic barostat's per-axis driving pressure.
std::array<double, 3>
NoseHooverNH::compute_axis_KE(const cpu::LaunchContext& ctx) const {
    // `ctx.frame` is a reference member, so it stays mutable through a
    // const `ctx` -- bind non-const to call the (non-const) `span()`.
    const auto& f = ctx.frame;
    const int n = owned_count(ctx);
    const StorageReal* __restrict sp_mass = f.span(kAtom_mass);
    const StorageReal* __restrict sp_vx = f.span(kAtom_vx);
    const StorageReal* __restrict sp_vy = f.span(kAtom_vy);
    const StorageReal* __restrict sp_vz = f.span(kAtom_vz);
    double kx = 0.0, ky = 0.0, kz = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : kx, ky, kz)
    for (int i = 0; i < n; ++i) {
        const double m = sp_mass[i];
        kx += m * sp_vx[i] * sp_vx[i];
        ky += m * sp_vy[i] * sp_vy[i];
        kz += m * sp_vz[i] * sp_vz[i];
    }
    double ke[3] = {.5 * ctx.runtime.units.kinetic_energy(kx),
                    .5 * ctx.runtime.units.kinetic_energy(ky),
                    .5 * ctx.runtime.units.kinetic_energy(kz)};
#ifdef ATV_HAS_MPI
    if (ctx.runtime.mpi_size > 1 && ctx.runtime.md.dd
        && ctx.runtime.md.dd->cart_comm != MPI_COMM_NULL) {
        double local[3] = {ke[0], ke[1], ke[2]};
        MPI_Allreduce(local, ke, 3, MPI_DOUBLE, MPI_SUM,
                      ctx.runtime.md.dd->cart_comm);
    }
#endif
    return {ke[0], ke[1], ke[2]};
}

/// @see LAMMPS `FixNH::nhc_temp_integrate()` (`src/fix_nh.cpp`).
void NoseHooverNH::nhc_atoms_half(const cpu::LaunchContext& ctx,
                                  double half_dt) {
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    const double scale = ATV::md::nhc_half_step(
        eta_t_.data(), eta_t_dot_.data(), Q_t_.data(), mtchain_, KE_global_,
        n_dof_ * kT_, kT_, half_dt, tdrag_factor_, eta_t_dotdot_.data());
    if (ctx.at(ATV::md::Phase::end_of_step))
        ATV::md::rescale_kinetic_stress(f.meta.get(kStressKinetic).data(),
                                        scale, scale, scale);
    StorageReal* __restrict sp_vx = f.span(kAtom_vx);
    StorageReal* __restrict sp_vy = f.span(kAtom_vy);
    StorageReal* __restrict sp_vz = f.span(kAtom_vz);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        sp_vx[i] *= scale;
        sp_vy[i] *= scale;
        sp_vz[i] *= scale;
    }
}

/// @see LAMMPS `FixNH::nhc_press_integrate()` (`src/fix_nh.cpp`). The
///      innermost-link force `(W·ε̇² - kT)/Q_b[0]` matches LAMMPS's
///      `(kecurrent - lkt_press)/etap_mass[0]` with `lkt_press = kt`
///      for `pstyle == ISO`.
void NoseHooverNH::nhc_baro_half(double half_dt) {
    if (mpchain_ == 0)
        return;
    double kinetic = 0;
    for (int axis = 0; axis < 3; ++axis)
        if (couple_axis_[axis])
            kinetic += axis_mass_ * eps_dot_[axis] * eps_dot_[axis];
    kinetic *= 0.5;
    const double scale = ATV::md::nhc_half_step(
        eta_b_.data(), eta_b_dot_.data(), Q_b_.data(), mpchain_, kinetic,
        (pdim_ == 3 && !couple_xy_ ? 1 : pdim_) * kT_, kT_, half_dt,
        pdrag_factor_, eta_b_dotdot_.data());
    for (int axis = 0; axis < 3; ++axis)
        if (couple_axis_[axis])
            eps_dot_[axis] *= scale;
}

/// @see LAMMPS `FixNH::nh_omega_dot()` + `FixNH::couple()` (`src/fix_nh.cpp`).
///      Atomiverse integrates a per-axis `ε̇_α` for each barostatted
///      axis, mirroring LAMMPS's per-axis `omega_dot[i]` loop guarded by
///      `p_flag[i]`, and applies LAMMPS's `couple()` pressure-averaging
///      rule.
///
/// **Pressure coupling (mirrors `FixNH::couple()`).** When all three
/// axes are barostatted (`pdim_ == 3` — LAMMPS `pstyle == ISO` /
/// `pcouple == XYZ`), `couple()` sets every `p_current[i]` to the
/// *averaged* pressure `trace(σ)/(3V)`; the three `omega_dot` are then
/// driven by the identical force and stay equal — a single isotropic
/// volume DOF. When only some axes are active, each uses its own
/// diagonal stress `σ_αα/V`. Honouring this averaging is what makes the
/// all-axes case reduce **bit-for-bit** to the legacy isotropic scalar
/// `G_ε` (msu-pe-align-01 ac-004 regression guard) — driving the three
/// axes from the slightly-unequal instantaneous per-axis stress would
/// be a different (still valid) trajectory.
///
/// The MTK correction is twice the kinetic energy of the active axes
/// divided by the product of the number of active axes and the atom count.
void NoseHooverNH::update_eps_dot(const cpu::LaunchContext& ctx,
                                  double half_dt) {
    const auto& f = ctx.frame;
    const double V = f.box.volume();
    if (V <= 0.0)
        return;

    // Standard MTK sign convention (Tuckerman 2006, LAMMPS `fix_nh.cpp`):
    // pressure positive ⇔ compressive. `frame.meta.get(kStress)[0..2]` holds the
    // per-axis pair-virial diagonal; the kinetic diagonal `2·KE_α` is
    // computed fresh from the current velocities (NOT
    // `frame.meta.get(kStressKinetic)`, which holds the previous step's
    // end-of-step velocities, before `kick_v_by_force` / `scale_v_by_baro`
    // — a stale kinetic part pumped a runaway box drift; see
    // tests/cpu/md/test_lammps_npt_parity.cpp).
    //
    // Why a *fresh per-axis* kinetic diagonal: `scale_v_by_baro` scales
    // velocity component α by `exp(-ε̇_α·dt/2)`, removing `2·ε̇_α·KE_α`
    // from the atom KE. For the per-axis Trotter split to be symplectic,
    // the barostat must absorb exactly that — i.e. axis α's driving
    // pressure must carry its OWN `2·KE_α`, not a `2·KE/3` isotropic
    // estimate. Driving a genuinely-anisotropic barostat from the
    // isotropic KE split leaves a residual that drifts the MTK
    // Hamiltonian secularly (caught by Slow_AnisoNptConserves…).
    const std::array<double, 3> ke_axis = compute_axis_KE(ctx);

    // Reduce has published the global virial before the end-of-step NPT
    // update. The next initial_integrate reads the same global tensor.
    const auto& vir = f.meta.get(kStress);
    // Per-axis virial + kinetic diagonal, with LAMMPS `couple()` averaging:
    //   * couple_xy  → average (xx,yy) only; z independent (semi-isotropic)
    //   * pdim==3 and not couple_xy → full ISO average of all three
    //     (bit-identical to the legacy scalar G_ε)
    double diag[3] = {vir[0] + 2.0 * ke_axis[0], vir[1] + 2.0 * ke_axis[1],
                      vir[2] + 2.0 * ke_axis[2]};
    if (couple_xy_ && couple_axis_[0] && couple_axis_[1]) {
        const double ave_xy = 0.5 * (diag[0] + diag[1]);
        diag[0] = diag[1] = ave_xy;
    } else if (pdim_ == 3) {
        const double ave = (1.0 / 3.0) * (diag[0] + diag[1] + diag[2]);
        diag[0] = diag[1] = diag[2] = ave;
    }

    // Per-axis pressure targets. Default: hydrostatic P_target_ on every
    // active axis. With surface tension γ, the lateral target is
    //   P_⊥ = P_n − n_surf · γ / L_z
    // (P_n ≡ P_target_; z keeps P_n). When γ==0 this collapses to
    // semi-isotropic isobaric NPT under couple_xy.
    // LAMMPS `p_target / nktv2p`: the target in energy/volume.
    const double P_n = P_target_ / nktv2p_;
    double P_tgt[3] = {P_n, P_n, P_n};
    if (couple_xy_ && gamma_ != 0.0) {
        const double Lz = f.box.length(2);
        if (Lz > 0.0) {
            const double Plat =
                P_n - static_cast<double>(n_surfaces_) * gamma_ / Lz;
            P_tgt[0] = P_tgt[1] = Plat;
        }
    }

    double mtk_active_ke = 0.0;
    for (int a = 0; a < 3; ++a)
        if (couple_axis_[a])
            mtk_active_ke += ke_axis[a];
    const BigInt N_atoms = n_atoms_global_;
    const double mtk_term =
        (pdim_ > 0)
            ? 2.0 * mtk_active_ke / (static_cast<double>(pdim_) * N_atoms)
            : 0.0;

    if (couple_xy_ && couple_axis_[0] && couple_axis_[1]) {
        // Lateral DOF: one shared strain rate from averaged P_⊥.
        const double P_xy = diag[0] / V;
        const double G_xy = (V * (P_xy - P_tgt[0]) + mtk_term) / axis_mass_;
        eps_dot_[0] += G_xy * half_dt;
        eps_dot_[0] *= pdrag_factor_;
        eps_dot_[1] = eps_dot_[0];
        if (couple_axis_[2]) {
            const double P_z = diag[2] / V;
            const double G_z = (V * (P_z - P_tgt[2]) + mtk_term) / axis_mass_;
            eps_dot_[2] += G_z * half_dt;
            eps_dot_[2] *= pdrag_factor_;
        }
    } else {
        for (int a = 0; a < 3; ++a) {
            if (!couple_axis_[a])
                continue; // rigid axis: ε̇_α stays 0.
            const double P_axis = diag[a] / V;
            const double G_eps_a =
                (V * (P_axis - P_tgt[a]) + mtk_term) / axis_mass_;
            eps_dot_[a] += G_eps_a * half_dt;
            eps_dot_[a] *= pdrag_factor_;
        }
    }
}

/// @see LAMMPS `FixNH::nh_v_press()` (`src/fix_nh.cpp`). LAMMPS scales
///      velocity component α by `exp(-dt/2·(ω̇_α + mtk_term2))` (two
///      `dt/4` applications); `mtk_term2 = Σ_active ω̇/(pdim·N)`.
///
/// Atomiverse generalises the legacy isotropic `exp(-(1+3/N_dof)·ε̇·dt/2)`
/// to a per-axis factor: velocity component α scales by
/// `exp(-(ε̇_α + mtk_term2)·dt/2)`. A rigid axis (`couple_axis_[α]==false`,
/// `ε̇_α == 0`) still receives the global `mtk_term2` coupling — exactly
/// LAMMPS, where `mtk_term2` is added to every component's factor.
///
/// LAMMPS-exact: `mtk_term2 = Σ_{α active} ω̇ / (pdim·N)`
/// (`fix_nh.cpp:2564-2569`). For `pdim=3` with `Σ_active ε̇ = 3·ε̇` this
/// reduces to `ε̇/N`, and combined with `n_dof ≈ 3N` the per-axis
/// factor matches the legacy `exp(-(1+3/N_dof)·ε̇·dt/2)` at
/// equipartition. For `pdim<3` it follows LAMMPS exactly, restoring
/// anisotropic-NPT alignment under partial coupling.
void NoseHooverNH::scale_v_by_baro(const cpu::LaunchContext& ctx,
                                   double half_dt) {
    auto& f = ctx.frame;
    const int n = owned_count(ctx);

    // MTK velocity-coupling term — LAMMPS-exact (`fix_nh.cpp:2564-2569`):
    //   mtk_term2 = Σ_{α active} ω̇ / (pdim·N).
    double sum_eps_dot = 0.0;
    for (int a = 0; a < 3; ++a)
        if (couple_axis_[a])
            sum_eps_dot += eps_dot_[a];
    const BigInt N_atoms = n_atoms_global_;
    const double mtk_term2 =
        (pdim_ > 0) ? sum_eps_dot / (static_cast<double>(pdim_) * N_atoms)
                    : 0.0;

    const double sx = std::exp(-(eps_dot_[0] + mtk_term2) * (0.5 * half_dt));
    const double sy = std::exp(-(eps_dot_[1] + mtk_term2) * (0.5 * half_dt));
    const double sz = std::exp(-(eps_dot_[2] + mtk_term2) * (0.5 * half_dt));

    if (ctx.at(ATV::md::Phase::end_of_step))
        ATV::md::rescale_kinetic_stress(f.meta.get(kStressKinetic).data(),
                                        sx * sx, sy * sy, sz * sz);
    StorageReal* __restrict sp_vx = f.span(kAtom_vx);
    StorageReal* __restrict sp_vy = f.span(kAtom_vy);
    StorageReal* __restrict sp_vz = f.span(kAtom_vz);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        sp_vx[i] = sp_vx[i] * sx * sx;
        sp_vy[i] = sp_vy[i] * sy * sy;
        sp_vz[i] = sp_vz[i] * sz * sz;
    }

    // KE bookkeeping. Isotropic fast-path: when all three scale factors
    // are identical (the all-axes-coupled case, or any case where the
    // active `ε̇_α` happen to coincide) the cached `KE_global_` scales
    // multiplicatively — algebraically identical to the legacy
    // `KE_global_ *= scale*scale` and MPI-safe without a reduction
    // (ac-004 bit-stability). Otherwise the per-axis scaling does not
    // factor through a single scalar, so `KE_global_` is recomputed
    // from the post-scale velocities (`compute_global_KE` is itself
    // MPI-aware, summing across ranks).
    if (sx == sy && sy == sz) {
        KE_global_ *= (sx * sx) * (sx * sx);
    } else {
        KE_global_ = compute_global_KE(ctx.runtime, ctx.frame, n);
    }
}

/// @see LAMMPS `FixNH::nve_v()` (`src/fix_nh.cpp`) — the half-step
///      velocity kick `v += dtf·f/m` with `dtf = 0.5·dt·ftm2v`; with a
///      `drift` step, `FixNH::nve_x()` in the same sweep.
void NoseHooverNH::kick_v_by_force(const cpu::LaunchContext& ctx,
                                   double half_dt, double drift) {
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    const double dtf = ctx.runtime.units.velocity_impulse(half_dt);

    const StorageReal* __restrict sp_mass = f.span(kAtom_mass);
    StorageReal* __restrict sp_vx = f.span(kAtom_vx);
    StorageReal* __restrict sp_vy = f.span(kAtom_vy);
    StorageReal* __restrict sp_vz = f.span(kAtom_vz);
    const AccReal* __restrict sp_fx = f.span(kAtom_fx);
    const AccReal* __restrict sp_fy = f.span(kAtom_fy);
    const AccReal* __restrict sp_fz = f.span(kAtom_fz);
    if (drift > 0.0) {
        StorageReal* __restrict sp_x = f.span(kAtom_x);
        StorageReal* __restrict sp_y = f.span(kAtom_y);
        StorageReal* __restrict sp_z = f.span(kAtom_z);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            const double dtfm = dtf / sp_mass[i];
            sp_vx[i] = std::fma(dtfm, sp_fx[i], sp_vx[i]);
            sp_vy[i] = std::fma(dtfm, sp_fy[i], sp_vy[i]);
            sp_vz[i] = std::fma(dtfm, sp_fz[i], sp_vz[i]);
            sp_x[i] = std::fma(drift, sp_vx[i], sp_x[i]);
            sp_y[i] = std::fma(drift, sp_vy[i], sp_y[i]);
            sp_z[i] = std::fma(drift, sp_vz[i], sp_z[i]);
        }
        return;
    }
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        const double dtfm = dtf / sp_mass[i];
        sp_vx[i] = std::fma(dtfm, sp_fx[i], sp_vx[i]);
        sp_vy[i] = std::fma(dtfm, sp_fy[i], sp_vy[i]);
        sp_vz[i] = std::fma(dtfm, sp_fz[i], sp_vz[i]);
    }
    // KE invalidated; will be recomputed at end_of_step.
}

/// @see LAMMPS FixNH::initial_integrate: remap, nve_x, remap.
/// Frame positions are relative to the lower bounds of the changing cell.
void NoseHooverNH::propagate_x_and_box(const cpu::LaunchContext& ctx,
                                       double dt) {
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    // LAMMPS remap: exp(dto * omega_dot) with dto = dt/2 of this level.
    const double ax = std::exp(0.5 * dt * eps_dot_[0]);
    const double ay = std::exp(0.5 * dt * eps_dot_[1]);
    const double az = std::exp(0.5 * dt * eps_dot_[2]);

    // Hoisted once for both the owned drift loop and the ghost rescale
    // loop below.
    StorageReal* __restrict sp_x = f.span(kAtom_x);
    StorageReal* __restrict sp_y = f.span(kAtom_y);
    StorageReal* __restrict sp_z = f.span(kAtom_z);
    const StorageReal* sp_vx = f.span(kAtom_vx);
    const StorageReal* sp_vy = f.span(kAtom_vy);
    const StorageReal* sp_vz = f.span(kAtom_vz);

    const int total = force_count(ctx);
    const double half[] = {ax, ay, az};
    Mat3 cell = f.box.cell();
    if (f.box.is_orthorhombic()
        || (eps_dot_[0] == eps_dot_[1] && eps_dot_[1] == eps_dot_[2])) {
        using ATV::md::internal::nh_drift;
        const double sx = std::expm1(dt * eps_dot_[0]);
        const double sy = std::expm1(dt * eps_dot_[1]);
        const double sz = std::expm1(dt * eps_dot_[2]);
        const double strain[] = {sx, sy, sz};
        const double drift[] = {dt * ax, dt * ay, dt * az};
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i)
                cell(i, j) = std::fma(cell(i, j), strain[j], cell(i, j));
        for (auto* shake = ctx.runtime.md.shake; shake;
             shake = shake->next_shake_)
            shake->solve_shake_(ctx, true, barostat_ ? &cell : nullptr, strain,
                                drift);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            sp_x[i] = nh_drift(sp_x[i], sp_vx[i], sx, drift[0]);
            sp_y[i] = nh_drift(sp_y[i], sp_vy[i], sy, drift[1]);
            sp_z[i] = nh_drift(sp_z[i], sp_vz[i], sz, drift[2]);
        }
        if (!barostat_)
            return; // Fixed cell, including its revision.
        // Only owners drift. Their periodic ghosts follow both box remaps.
#pragma omp parallel for schedule(static) if (total > n)
        for (int i = n; i < total; ++i) {
            sp_x[i] = std::fma(sp_x[i], sx, sp_x[i]);
            sp_y[i] = std::fma(sp_y[i], sy, sp_y[i]);
            sp_z[i] = std::fma(sp_z[i], sz, sp_z[i]);
        }
    } else {
        // FixNH::remap scales xy with y, and xz/yz with z. Frame stores
        // lattice vectors in columns, so each column gets its own factor.
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i)
                cell(i, j) *= half[j];
        // Both half-remaps preserve fractional coordinates. Since H changes
        // to H D, their Cartesian transform is the same H D H^-1.
        const Mat3 remap = cell * f.box.inv_cell();
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i)
                cell(i, j) *= half[j];
        const double drift[] = {dt, dt, dt};
        for (auto* shake = ctx.runtime.md.shake; shake;
             shake = shake->next_shake_)
            shake->solve_shake_(ctx, true, &cell, nullptr, drift, &remap);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < total; ++i) {
            Vec3 r = remap * Vec3{sp_x[i], sp_y[i], sp_z[i]};
            if (i < n)
                r = r + Vec3{sp_vx[i], sp_vy[i], sp_vz[i]} * dt;
            r = remap * r;
            sp_x[i] = r[0];
            sp_y[i] = r[1];
            sp_z[i] = r[2];
        }
    }
    f.box.set_cell(cell);

    // The per-rank slab bounds (sublo/subhi) were set by Backend::set_frame
    // from the box at that point. NPT just changed the box -- if we don't
    // refresh the slab, the next Migrate / HaloExchange will see
    // owned-atom positions that no longer fit the stale boundary, yielding
    // out-of-range cell-list indices and a crash. compute_sublo_subhi is
    // O(1) (three multiplies) and is called identically on every rank, so
    // the partition stays consistent.
    //
    // We deliberately do NOT bump `neighbor_generation` here. An earlier
    // revision did, to force a full halo rebuild + migration every NPT
    // step — a workaround for the MSU-PE multi-rank collapse that was in
    // fact a stale special-bonds exclusion map in `PairLJCut` (fixed
    // there). Forcing per-step reneighbor made the 8-rank run ~10×
    // slower for no correctness benefit: `Comm::exchange` (every_=10) and
    // `CommBrick` (every_=10 + position-only refresh in between,
    // which already rescales ghosts as the box breathes) keep the halo
    // valid on the standard LAMMPS-style cadence. Migration still fires
    // promptly whenever an owner crosses a slab boundary because the
    // refreshed `sublo/subhi` above feeds the next scheduled migration.
    if (cpu::multi_rank_dd(ctx.runtime)) {
        ctx.runtime.md.dd->compute_sublo_subhi(f.box);
    }
}

/// @brief MTK extended (conserved) Hamiltonian — the quantity an exact
///        symplectic NPT integrator holds constant. Atom KE + PE +
///        barostat KE + both NHC chains' KE/PE + p·V.
/// @see LAMMPS `FixNH::compute_scalar()` (`src/fix_nh.cpp`) — the same
///      thermostat+barostat energy LAMMPS adds to PE+KE for its
///      `econserve` thermo keyword.
double NoseHooverNH::extended_hamiltonian(const cpu::LaunchContext& ctx) const {
    const auto& f = ctx.frame;
    // Atom kinetic + potential energy.
    double H = f.meta.get(kKinetic) + f.meta.get(kEnergy);
    for (int a = 0; a < 3; ++a)
        if (couple_axis_[a])
            H += 0.5 * axis_mass_ * eps_dot_[a] * eps_dot_[a];
    // Nosé-Hoover chain kinetic energies Σ ½·Q·η̇².
    for (int k = 0; k < mtchain_; ++k) {
        const auto i = static_cast<std::size_t>(k);
        H += 0.5 * Q_t_[i] * eta_t_dot_[i] * eta_t_dot_[i];
    }
    for (int k = 0; k < mpchain_; ++k) {
        const auto i = static_cast<std::size_t>(k);
        H += 0.5 * Q_b_[i] * eta_b_dot_[i] * eta_b_dot_[i];
    }
    // Chain potential energies. The atom chain's innermost link
    // thermostats all N_dof atomic DOFs (potential N_dof·kT·η_t[0]);
    // every other atom-chain link contributes kT·η. Without a thermostat
    // the atom chain stays at rest and contributes nothing.
    if (thermostat_) {
        H += static_cast<double>(n_dof_) * kT_ * eta_t_[0];
        for (int k = 1; k < mtchain_; ++k)
            H += kT_ * eta_t_[static_cast<std::size_t>(k)];
    }
    // FixNH::compute_scalar counts each active pressure axis in lkt_press.
    if (mpchain_ > 0)
        H += pdim_ * kT_ * eta_b_[0];
    for (int k = 1; k < mpchain_; ++k)
        H += kT_ * eta_b_[static_cast<std::size_t>(k)];
    if (pdim_ > 0)
        H += P_target_ / nktv2p_ * (f.box.volume() - reference_volume_);
    return H;
}

/// @see LAMMPS `FixNH::initial_integrate()` (front-half P1-P6) and
///      `FixNH::final_integrate()` (back-half P7-P11), `src/fix_nh.cpp`.
///      Atomiverse splits LAMMPS's `final_integrate()` across the MD
///      `final_integrate` phase (P7) and `end_of_step` (P8-P11) so the
///      `Reduce` MPI all-reduce can run in between.
void NoseHooverNH::launch(const cpu::LaunchContext& ctx) {
    if (n_dof_ != ctx.runtime.md.n_dof_global) {
        n_dof_ = ctx.runtime.md.n_dof_global;
        Q_t_[0] = static_cast<double>(n_dof_) * kT_ * tau_T_ * tau_T_;
    }
    const int n = owned_count(ctx);
    const double half_dt = 0.5 * dt_;
    // LAMMPS FixNH::initial_integrate_respa / final_integrate_respa: the
    // chains, barostat and nh_v_press run on the outermost level only; every
    // level kicks with its own step; the innermost level remaps and drifts
    // with its own step. Under Verlet the one level is both.
    const int level = ctx.runtime.md.respa_level;
    const auto* respa = level >= 0 ? ctx.runtime.md.respa : nullptr;
    const bool outermost = !respa || level == respa->outermost();
    const bool innermost = !respa || level == 0;
    const double step = respa ? respa->step(level, dt_) : dt_;
    // FixNH::initial_integrate without pstat_flag: nve_x right after nve_v
    // and no remap, so one sweep does both and the box revision stays put
    // (nothing keyed to the cell, such as the PPPM influence function, is
    // rebuilt every step).
    // SHAKE needs the kicked velocities before committing any positions.
    const bool separate_drift =
        innermost && (barostat_ || ctx.runtime.md.shake);
    const double drift = innermost && !separate_drift ? step : 0.0;

    if (ctx.at(ATV::md::Phase::initial_integrate) && !outermost) {
        kick_v_by_force(ctx, 0.5 * step, drift);
        if (separate_drift)
            propagate_x_and_box(ctx, step);
    } else if (ctx.at(ATV::md::Phase::initial_integrate)) {
        // Read actual velocities, including changes between run segments.
        KE_global_ = compute_global_KE(ctx.runtime, ctx.frame, n);
        // Interpolate the live thermostat setpoint for this step before
        // the chain integrates, mirroring LAMMPS `FixNH::initial_integrate`
        // calling `compute_temp_target()` ahead of `nhc_temp_integrate()`.
        // `compute_temp_target` updates `kT_`; recompute the atom-NHC
        // chain masses from it so the ramp preserves the chain
        // frequency, exactly as LAMMPS recomputes `eta_mass` each step
        // (`eta_mass_flag` is always set). With `T_stop == T_target`
        // (no ramp) `kT_` is constant ⇒ `Q_t_` is recomputed to
        // identical values, so the no-ramp path stays bit-stable.
        nhc_baro_half(half_dt);
        if (thermostat_) {
            compute_temp_target(ctx.step < nlast_ ? ctx.step + 1 : ctx.step);
            const double tau_T2 = tau_T_ * tau_T_;
            Q_t_[0] = static_cast<double>(n_dof_) * kT_ * tau_T2;
            for (int k = 1; k < mtchain_; ++k)
                Q_t_[static_cast<std::size_t>(k)] = kT_ * tau_T2;
        }

        // First half of Trotter (P1 -- P6). Outer-NHC order matches
        // LAMMPS `FixNH::initial_integrate` — `nhc_press_integrate()`
        // is called before `nhc_temp_integrate()`: the baro chain
        // is integrated *before* the atom chain so the velocity scaling
        // applied by `nhc_atoms_half` sees an `eps_dot` that already
        // reflects the baro-NHC update. Swapping these two breaks
        // Trotter symmetry with `end_of_step` and pumps a sustained
        // positive drift into `eps_dot` (~3e-4 /fs) that inflates the
        // box without bound (see spec nose-hoover-npt-trotter-fix.md).
        if (thermostat_)
            nhc_atoms_half(ctx, half_dt); // P2
        if (barostat_) {
            update_eps_dot(ctx, half_dt); // uses prev step's reduced stress
            scale_v_by_baro(ctx, half_dt);
        }
        kick_v_by_force(ctx, 0.5 * step, drift);
        if (separate_drift)
            propagate_x_and_box(ctx, step);

    } else if (ctx.at(ATV::md::Phase::final_integrate)) {
        // Force has been recomputed; second half-kick (P7).
        kick_v_by_force(ctx, 0.5 * step);

    } else if (ctx.at(ATV::md::Phase::end_of_step)) {
        // Reduce has run (frame.meta.get(kStress) globally reduced).
        // Recompute KE_global_ from CURRENT v before pressure step.
        KE_global_ = compute_global_KE(ctx.runtime, ctx.frame, n);

        if (barostat_) {
            scale_v_by_baro(ctx, half_dt); // P8
            update_eps_dot(ctx, half_dt);  // P9 -- new pressure
        }
        // Outer-NHC order reverses to atoms-then-baro on the back-half
        // to keep the full step symmetric Trotter. Matches LAMMPS
        // `FixNH::final_integrate` — `nhc_temp_integrate()` then
        // `nhc_press_integrate()`.
        if (thermostat_)
            nhc_atoms_half(ctx, half_dt); // P10
        nhc_baro_half(half_dt);           // P11

        // Rewrite frame.meta.get(kKinetic) so observers bound at end_of_step @ > -40
        // see the post-NPT kinetic energy.
        ctx.frame.meta.get(kKinetic) = KE_global_;

        // Publish the conserved MTK extended Hamiltonian for `Thermo`
        // and the conservation regression gate. Computed last, once the
        // atoms, box, ε̇ and both chains hold their end-of-step values.
        ctx.frame.meta.get(kConserved) = extended_hamiltonian(ctx);
    }
}

} // namespace md
} // namespace cpu
} // namespace ATV
