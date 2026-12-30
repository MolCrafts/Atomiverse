/// @file cpu/dynamics/nvt_sllod.cpp
/// @brief CPU NVT SLLOD. Formulas live in `core/sllod_flow.h`.

#include "atomiverse/cpu/dynamics/nvt_sllod.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/dynamics/internal/masses.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

namespace ATV::cpu::md
{
namespace
{

void read_upper(const Mat3& cell, double h[6])
{
    const double lower[3] = {cell(1, 0), cell(2, 0), cell(2, 1)};
    for (double v : lower)
    {
        if (v != 0.0)
            throw std::invalid_argument("NvtSllod: cell lower triangle must be zero");
    }
    h[0] = cell(0, 0);
    h[1] = cell(1, 1);
    h[2] = cell(2, 2);
    h[3] = cell(1, 2);
    h[4] = cell(0, 2);
    h[5] = cell(0, 1);
}

void write_upper(Box& box, const double h[6])
{
    Mat3 cell = box.cell();
    cell(0, 0) = h[0];
    cell(1, 1) = h[1];
    cell(2, 2) = h[2];
    cell(1, 2) = h[3];
    cell(0, 2) = h[4];
    cell(0, 1) = h[5];
    cell(1, 0) = 0;
    cell(2, 0) = 0;
    cell(2, 1) = 0;
    box.set_cell(cell);
}

} // namespace

NvtSllod::NvtSllod(double temperature_K, double tau, double dt, double rate, int direction, int tchain, bool psllod)
    : T_(temperature_K), tau_(tau), dt_(dt), rate_(rate), dir_(direction), tchain_(tchain), psllod_(psllod)
{
    if (!(T_ > 0.0) || !std::isfinite(T_))
        throw std::invalid_argument("NvtSllod: temperature must be positive");
    if (!(tau_ > 0.0) || !std::isfinite(tau_))
        throw std::invalid_argument("NvtSllod: tau must be positive");
    if (!(dt_ > 0.0) || !std::isfinite(dt_))
        throw std::invalid_argument("NvtSllod: dt must be positive");
    if (!std::isfinite(rate_))
        throw std::invalid_argument("NvtSllod: rate must be finite");
    if (dir_ < 0 || dir_ > 5)
        throw std::invalid_argument("NvtSllod: direction must be 0..5 (x y z yz xz xy)");
    if (tchain_ < 1)
        throw std::invalid_argument("NvtSllod: tchain must be at least 1");
}

void NvtSllod::build(const cpu::BuildContext& ctx)
{
    internal::require_masses(ctx.frame, 0, "NvtSllod");
    n_dof_ = ctx.runtime.md.n_dof_global;
    armed_ = false;
    kicked_ = false;
    step_ = 0;
    flow_ = {};
    eta_.assign(tchain_, 0.0);
    eta_dot_.assign(tchain_, 0.0);
    eta_mass_.assign(tchain_, 0.0);
    if (n_dof_ > 0)
    {
        ATV::md::sllod_chain_masses(eta_mass_.data(), tchain_, static_cast<double>(n_dof_),
                                    ctx.runtime.units.boltzmann_constant() * T_, tau_);
    }
    ke_current_ = 0;
    ke_valid_ = false;
}

void NvtSllod::capture_(const cpu::LaunchContext& ctx)
{
    read_upper(ctx.frame.box.cell(), flow_.h0);
    for (int i = 0; i < 6; ++i)
        flow_.h[i] = flow_.h0[i];
    flow_.rate = rate_;
    flow_.dt = dt_;
    flow_.dir = dir_;
    ATV::md::sllod_erate_rates(flow_.h0, rate_, dir_, flow_.h_rate, flow_.h_ratelo);
    if (!ATV::md::sllod_refresh(flow_))
        throw std::invalid_argument("NvtSllod: box edge must be positive");
    armed_ = true;
}

// KE of the velocity relative to the streaming profile at the current position.
double NvtSllod::peculiar_ke_(const cpu::LaunchContext& ctx) const
{
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    const StorageReal* __restrict mass = f.span(kAtom_mass);
    const StorageReal* __restrict vx = f.span(kAtom_vx);
    const StorageReal* __restrict vy = f.span(kAtom_vy);
    const StorageReal* __restrict vz = f.span(kAtom_vz);
    const StorageReal* __restrict x = f.span(kAtom_x);
    const StorageReal* __restrict y = f.span(kAtom_y);
    const StorageReal* __restrict z = f.span(kAtom_z);

    double ke_local = 0;
#pragma omp parallel for schedule(static) reduction(+ : ke_local)
    for (int i = 0; i < n; ++i)
    {
        double bx = 0;
        double by = 0;
        double bz = 0;
        ATV::md::sllod_deform_bias(x[i], y[i], z[i], flow_.h_inv, flow_.h_rate, flow_.h_ratelo, bx, by, bz);
        const double px = vx[i] - bx;
        const double py = vy[i] - by;
        const double pz = vz[i] - bz;
        ke_local += mass[i] * (px * px + py * py + pz * pz);
    }
    ke_local = .5 * ctx.runtime.units.kinetic_energy(ke_local);

    double ke = ke_local;
#ifdef ATV_HAS_MPI
    if (ctx.runtime.mpi_size > 1 && ctx.runtime.md.dd && ctx.runtime.md.dd->cart_comm != MPI_COMM_NULL)
    {
        MPI_Allreduce(&ke_local, &ke, 1, MPI_DOUBLE, MPI_SUM, ctx.runtime.md.dd->cart_comm);
    }
#endif
    return ke;
}

// The streaming velocity is removed before the scaling and restored after it.
// `measure` computes the peculiar kinetic energy; initial_integrate reuses the
// value the previous half-step left scaled.
void NvtSllod::thermostat_(const cpu::LaunchContext& ctx, bool measure)
{
    // Streaming still accelerates a single atom without a thermostat.
    double scale = 1.0;
    if (n_dof_ > 0 && eta_mass_[0] > 0.0)
    {
        if (measure || !ke_valid_)
            ke_current_ = peculiar_ke_(ctx);
        ke_valid_ = true;

        const double kT = ctx.runtime.units.boltzmann_constant() * T_;
        scale = ATV::md::sllod_nhc_half(eta_.data(), eta_dot_.data(), eta_mass_.data(), tchain_, ke_current_,
                                        n_dof_ * kT, kT, dt_);
    }

    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    StorageReal* __restrict vx = f.span(kAtom_vx);
    StorageReal* __restrict vy = f.span(kAtom_vy);
    StorageReal* __restrict vz = f.span(kAtom_vz);
    const StorageReal* __restrict x = f.span(kAtom_x);
    const StorageReal* __restrict y = f.span(kAtom_y);
    const StorageReal* __restrict z = f.span(kAtom_z);
    const auto sweep = [&]<bool Psllod> {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i)
            ATV::md::sllod_velocity_half<Psllod>(flow_, scale, x[i], y[i], z[i], vx[i], vy[i], vz[i]);
    };
    if (psllod_)
    {
        sweep.operator()<true>();
    }
    else
    {
        sweep.operator()<false>();
    }
}

void NvtSllod::nve_v_(const cpu::LaunchContext& ctx) const
{
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    const StorageReal* __restrict mass = f.span(kAtom_mass);
    StorageReal* __restrict vx = f.span(kAtom_vx);
    StorageReal* __restrict vy = f.span(kAtom_vy);
    StorageReal* __restrict vz = f.span(kAtom_vz);
    const AccReal* __restrict fx = f.span(kAtom_fx);
    const AccReal* __restrict fy = f.span(kAtom_fy);
    const AccReal* __restrict fz = f.span(kAtom_fz);
    const double dtf = ctx.runtime.units.velocity_impulse(0.5 * dt_);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i)
    {
        const double dtfm = dtf / mass[i];
        vx[i] += dtfm * fx[i];
        vy[i] += dtfm * fy[i];
        vz[i] += dtfm * fz[i];
    }
}

// Drift under shear. Keep coordinates continuous for the Verlet displacement
// check until a flip guarantees a rebuild.
void NvtSllod::nve_x_(const cpu::LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    StorageReal* __restrict x = f.span(kAtom_x);
    StorageReal* __restrict y = f.span(kAtom_y);
    StorageReal* __restrict z = f.span(kAtom_z);
    StorageReal* __restrict vx = f.span(kAtom_vx);
    StorageReal* __restrict vy = f.span(kAtom_vy);
    StorageReal* __restrict vz = f.span(kAtom_vz);
    const bool shear_flip = dir_ >= 3 && ATV::md::sllod_flip_pending(flow_);
    ImageInt* image = f.span(kAtom_image);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i)
    {
        double px = x[i];
        double py = y[i];
        double pz = z[i];
        double ux = vx[i];
        double uy = vy[i];
        double uz = vz[i];
        if (shear_flip)
        {
            // Only crossings outstanding before this drift need a velocity
            // jump. Translate in the old cell, preserving r + dt*v - H*n.
            // pre_exchange remaps new crossings without a second jump.
            double dx = ux;
            double dy = uy;
            double dz = uz;
            int shift[3];
            ATV::md::sllod_pbc(px, py, pz, ux, uy, uz, flow_.h, flow_.h_inv, flow_.h_rate, shift);
            ImageInt* flags = image + 3 * static_cast<std::ptrdiff_t>(i);
            for (int d = 0; d < 3; ++d)
                flags[d] += shift[d];
            ATV::md::sllod_drift(flow_, px, py, pz, dx, dy, dz);
        }
        else
        {
            ATV::md::sllod_drift(flow_, px, py, pz, ux, uy, uz, psllod_);
        }
        x[i] = px;
        y[i] = py;
        z[i] = pz;
        vx[i] = ux;
        vy[i] = uy;
        vz[i] = uz;
    }
}

// A flip (new tilts, image flip, remap) wraps without a velocity jump. The
// later periodic wrap sees an already wrapped atom on that step.
void NvtSllod::pre_exchange_(const cpu::LaunchContext& ctx)
{
    const bool flip = ATV::md::sllod_flip_pending(flow_);
    if (flip)
    {
        ATV::md::sllod_apply_flip(flow_);
        if (!ATV::md::sllod_refresh(flow_))
            throw std::invalid_argument("NvtSllod: box edge must be positive");
        write_upper(ctx.frame.box, flow_.h);
    }
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    StorageReal* x = f.span(kAtom_x);
    StorageReal* y = f.span(kAtom_y);
    StorageReal* z = f.span(kAtom_z);
    StorageReal* vx = f.span(kAtom_vx);
    StorageReal* vy = f.span(kAtom_vy);
    StorageReal* vz = f.span(kAtom_vz);
    ImageInt* image = f.span(kAtom_image);
    const int flips[3] = {flow_.flip[0], flow_.flip[1], flow_.flip[2]};
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i)
    {
        ImageInt* flags = image + 3 * static_cast<std::ptrdiff_t>(i);
        int box[3] = {static_cast<int>(flags[0]), static_cast<int>(flags[1]), static_cast<int>(flags[2])};
        if (flip)
            ATV::md::sllod_image_flip(box[0], box[1], box[2], flips);
        double px = x[i];
        double py = y[i];
        double pz = z[i];
        double ux = vx[i];
        double uy = vy[i];
        double uz = vz[i];
        int shift[3];
        ATV::md::sllod_pbc(px, py, pz, ux, uy, uz, flow_.h, flow_.h_inv, flip ? nullptr : flow_.h_rate, shift);
        for (int d = 0; d < 3; ++d)
            flags[d] = static_cast<ImageInt>(box[d] + shift[d]);
        x[i] = px;
        y[i] = py;
        z[i] = pz;
        vx[i] = ux;
        vy[i] = uy;
        vz[i] = uz;
    }
    flow_.flip[0] = flow_.flip[1] = flow_.flip[2] = 0;
}

void NvtSllod::end_of_step_(const cpu::LaunchContext& ctx)
{
    const long long next = step_ + 1;
    if (dir_ < 3)
    {
        double h_new[6];
        ATV::md::sllod_box_at(flow_.h0, rate_, dt_, dir_, next, h_new);
        if (!(h_new[dir_] > 0.0))
            throw std::invalid_argument("NvtSllod: deformed edge is not positive");
    }
    const double shift = ATV::md::sllod_advance_box(flow_, next);
    if (!ATV::md::sllod_refresh(flow_))
        throw std::invalid_argument("NvtSllod: box edge must be positive");
    write_upper(ctx.frame.box, flow_.h);
    // The flip runs in the next step's pre_exchange, before that step's
    // neighbor build.
    if (ATV::md::sllod_flip_pending(flow_))
        ctx.runtime.md.reneighbor_requested = true;

    if (shift != 0.0)
    {
        auto& f = ctx.frame;
        StorageReal* coord = nullptr;
        switch (dir_)
        {
        case 0:
            coord = f.span(kAtom_x);
            break;
        case 1:
            coord = f.span(kAtom_y);
            break;
        default:
            coord = f.span(kAtom_z);
            break;
        }
        const int n_total = force_count(ctx);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n_total; ++i)
            coord[i] += shift;
    }
    step_ = next;
}

void NvtSllod::launch(const cpu::LaunchContext& ctx)
{
    if (!armed_)
        capture_(ctx);
    if (ctx.at(ATV::md::Phase::initial_integrate))
    {
        if (!kicked_)
        {
            auto& f = ctx.frame;
            const int n = owned_count(ctx);
            StorageReal* vx = f.span(kAtom_vx);
            StorageReal* vy = f.span(kAtom_vy);
            StorageReal* vz = f.span(kAtom_vz);
            const StorageReal* x = f.span(kAtom_x);
            const StorageReal* y = f.span(kAtom_y);
            const StorageReal* z = f.span(kAtom_z);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i)
            {
                double ux = vx[i];
                double uy = vy[i];
                double uz = vz[i];
                ATV::md::sllod_apply_bias(ux, uy, uz, x[i], y[i], z[i], flow_.h, flow_.grad_u, 0.0);
                vx[i] = ux;
                vy[i] = uy;
                vz[i] = uz;
            }
            kicked_ = true;
        }
        thermostat_(ctx, /*measure=*/false);
        nve_v_(ctx);
        nve_x_(ctx);
    }
    else if (ctx.at(ATV::md::Phase::pre_exchange))
    {
        pre_exchange_(ctx);
    }
    else if (ctx.at(ATV::md::Phase::final_integrate))
    {
        nve_v_(ctx);
        thermostat_(ctx, /*measure=*/true);
    }
    else if (ctx.at(ATV::md::Phase::end_of_step))
    {
        end_of_step_(ctx);
    }
}

} // namespace ATV::cpu::md
