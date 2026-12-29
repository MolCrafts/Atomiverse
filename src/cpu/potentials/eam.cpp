/// @file src/cpu/potentials/eam.cpp
/// @brief cpu::EAM + EAMPotential — analytic embedded-atom many-body style.
///
/// The density is accumulated over a half list and summed back to the owners;
/// the embedding derivative is then sent to the ghosts before the force pass.

#include "atomiverse/cpu/potentials/eam.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/eam_data/eam_tables.h"

namespace ATV::cpu
{

EAMPotential::EAMPotential(molrs::Element element, std::string_view name)
{
    const int z = static_cast<int>(element);
    for (const auto& row : eam_data::kSuttonChen)
    {
        if (row.z == z && name == row.name)
        {
            n_ = row.n;
            m_ = row.m;
            eps_ = row.eps;
            c_ = row.c;
            a_ = row.a;
            return;
        }
    }
    // No fallback: an unsupported element or name is a programming error, not a
    // reason to silently substitute something plausible.
    throw std::out_of_range("EAMPotential: no parameterization '" + std::string(name) + "' for Z=" + std::to_string(z));
}

EAM::EAM(EAMPotential potential, double cutoff) : pot_(potential), cutoff_(cutoff)
{
    if (!std::isfinite(cutoff) || cutoff <= 0.0)
        throw std::invalid_argument("EAM: cutoff must be finite and positive");
    // Sutton-Chen is a power law with no intrinsic range. Shift the pair term so
    // it reaches zero at the cutoff; without this a neighbour crossing the cutoff
    // steps the energy discontinuously and NVE stops conserving.
    phi_shift_ = potential.phi(cutoff);
}

void EAM::build(const cpu::BuildContext& ctx)
{
    if (!coefficients_.empty())
    {
        if (std::string_view(ctx.runtime.units.name()) != "metal")
            throw std::invalid_argument("EAM: use metal units for cdeam");
        prepare_neighbor_cell(ctx.frame);
        if (auto* arena = ctx.runtime.md.chunk_forces)
            arena->reserve(device::max_team(), ctx.frame.capacity());
        return;
    }
    const auto n = static_cast<std::size_t>(ctx.frame.nlocal());
    rho_.assign(n, 0.0);
    dF_.assign(n, 0.0);
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(threads, ctx.frame.capacity());
    rho_threads_.assign(threads > 1 ? threads : 0, std::vector<double>(n));
}

int EAM::pack_forward_comm(int n, const int* list, double* buf, int /*pbc_flag*/, const int* /*pbc*/)
{
    if (!coefficients_.empty())
    {
        for (int k = 0; k < n; ++k)
            buf = std::copy_n(response_[list[k]].begin(), 4, buf);
        return 4 * n;
    }
    for (int k = 0; k < n; ++k)
        buf[k] = dF_[static_cast<std::size_t>(list[k])];
    return n;
}

void EAM::unpack_forward_comm(int n, int first, const double* buf)
{
    if (!coefficients_.empty())
    {
        for (int k = 0; k < n; ++k)
            std::copy_n(buf + 4 * k, 4, response_[first + k].begin());
        return;
    }
    std::copy_n(buf, n, dF_.begin() + first);
}

int EAM::pack_reverse_comm(int n, int first, double* buf)
{
    if (!coefficients_.empty())
    {
        for (int k = 0; k < n; ++k)
            buf = std::copy_n(sums_[first + k].begin(), 3, buf);
        return 3 * n;
    }
    std::copy_n(rho_.begin() + first, n, buf);
    return n;
}

void EAM::unpack_reverse_comm(int n, const int* list, const double* buf)
{
    if (!coefficients_.empty())
    {
        for (int k = 0; k < n; ++k)
            for (int d = 0; d < 3; ++d)
                sums_[list[k]][d] += *buf++;
        return;
    }
    for (int k = 0; k < n; ++k)
        rho_[static_cast<std::size_t>(list[k])] += buf[k];
}

void EAM::launch(const cpu::LaunchContext& ctx)
{
    cpu::Frame& f = ctx.frame;
    const cpu::PairList* pl = ctx.runtime.md.pair_list;
    if (pl == nullptr)
        throw std::runtime_error("EAM: no half neighbor list published");
    const bool distributed = cpu::multi_rank_dd(ctx.runtime) ||
                             ((ctx.runtime.md.dd != nullptr) && (ctx.runtime.md.comm != nullptr) && f.nghost() > 0);
    if (distributed && ctx.runtime.md.comm == nullptr)
        throw std::runtime_error("EAM: spatial decomposition requires a communicator");
    if (!coefficients_.empty())
    {
        if (ctx.forces_requested && ctx.stress_requested)
            evaluate_cd<true, true>(ctx, distributed);
        else if (ctx.forces_requested)
            evaluate_cd<true, false>(ctx, distributed);
        else if (ctx.stress_requested)
            evaluate_cd<false, true>(ctx, distributed);
        else
            evaluate_cd<false, false>(ctx, distributed);
        return;
    }
    const auto& potential = std::get<EAMPotential>(pot_);
    const int n_active = cpu::force_count(ctx);
    const int n_owned = cpu::owned_count(ctx);
    rho_.resize(static_cast<std::size_t>(n_active));
    dF_.resize(static_cast<std::size_t>(n_active));
    for (auto& density : rho_threads_)
        density.resize(static_cast<std::size_t>(n_active));
    const double rc2 = cutoff_ * cutoff_;

    const StorageReal* __restrict x_ptr = f.span(kAtom_x);
    const StorageReal* __restrict y_ptr = f.span(kAtom_y);
    const StorageReal* __restrict z_ptr = f.span(kAtom_z);
    // One chunk per thread (static loops): thread t owns force slot t and
    // sum slot t, summed in slot order — deterministic per thread count.
    md::ForcePass forces(ctx);
    const int team = forces.team();
    forces.open(team);
#pragma omp parallel num_threads(team) if (team > 1)
    {
        int tid = 0;
        int team_size = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        team_size = omp_get_num_threads();
#endif
        const md::ForceRows force = forces.rows(tid);
        double e_total = 0.0;
        md::Voigt6 vir;
        double* v = vir.v;
        double* __restrict density = rho_threads_.empty() ? rho_.data() : rho_threads_[tid].data();
        std::fill_n(density, n_active, 0.0);
        double* __restrict fx_ptr = force.fx;
        double* __restrict fy_ptr = force.fy;
        double* __restrict fz_ptr = force.fz;

        // Newton on: each half-list pair contributes density to both endpoints.
        // Ghost contributions then return to owners.
#pragma omp for schedule(static)
        for (int ii = 0; ii < pl->inum; ++ii)
        {
            const int i = pl->ilist[ii];
            const int off = pl->firstneigh[i];
            const int nn = pl->numneigh[i];
            double rho_i = density[i];
            for (int jj = 0; jj < nn; ++jj)
            {
                const int j = pl->neighbors[off + jj];
                double dx = x_ptr[i] - x_ptr[j];
                double dy = y_ptr[i] - y_ptr[j];
                double dz = z_ptr[i] - z_ptr[j];
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 >= rc2)
                    continue;
                const double contribution = potential.f(std::sqrt(r2));
                rho_i += contribution;
                density[j] += contribution;
            }
            density[i] = rho_i;
        }
        // Finish density reduction before rank communication; MPI remains on
        // the initiating thread.
        if (!rho_threads_.empty())
        {
#pragma omp for schedule(static)
            for (int i = 0; i < n_active; ++i)
            {
                double value = 0.0;
                for (int thread = 0; thread < team_size; ++thread)
                    value += rho_threads_[thread][i];
                rho_[i] = value;
            }
        }
#pragma omp master
        {
            if (distributed)
                ctx.runtime.md.comm->reverse_comm(static_cast<ReversePacker&>(*this));
        }
#pragma omp barrier
#pragma omp for schedule(static)
        for (int i = 0; i < n_owned; ++i)
        {
            const double rho = rho_[static_cast<std::size_t>(i)];
            dF_[static_cast<std::size_t>(i)] = potential.dF(rho);
            e_total += potential.F(rho);
        }
#pragma omp master
        {
            if (distributed)
                ctx.runtime.md.comm->forward_comm(static_cast<ForwardPacker&>(*this));
        }
#pragma omp barrier
#pragma omp for schedule(static)
        for (int ii = 0; ii < pl->inum; ++ii)
        {
            const int i = pl->ilist[ii];
            const int off = pl->firstneigh[i];
            const int nn = pl->numneigh[i];
            for (int jj = 0; jj < nn; ++jj)
            {
                const int j = pl->neighbors[off + jj];
                double dx = x_ptr[i] - x_ptr[j];
                double dy = y_ptr[i] - y_ptr[j];
                double dz = z_ptr[i] - z_ptr[j];
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 >= rc2)
                    continue;
                const double r = std::sqrt(r2);
                const double phi = potential.phi(r);
                e_total += phi - phi_shift_;
                if (!ctx.forces_requested && !ctx.stress_requested)
                    continue;
                const double dE_dr =
                    -(potential.n() * phi + (dF_[static_cast<std::size_t>(i)] + dF_[static_cast<std::size_t>(j)]) *
                                                potential.m() * potential.f(r)) /
                    r;
                const double fpair = -dE_dr / r;
                if (ctx.forces_requested)
                {
                    fx_ptr[i] += fpair * dx;
                    fy_ptr[i] += fpair * dy;
                    fz_ptr[i] += fpair * dz;
                    fx_ptr[j] -= fpair * dx;
                    fy_ptr[j] -= fpair * dy;
                    fz_ptr[j] -= fpair * dz;
                }
                if (ctx.stress_requested)
                {
                    v[0] += dx * fpair * dx;
                    v[1] += dy * fpair * dy;
                    v[2] += dz * fpair * dz;
                    v[3] += dx * fpair * dy;
                    v[4] += dx * fpair * dz;
                    v[5] += dy * fpair * dz;
                }
            }
        }
        forces.store(tid, e_total, vir);
    } // chunk-owned Newton-on force accumulation
    const double e_total = forces.energy();
    f.meta.get(kEnergy) += e_total;
    f.meta.get(kEnergyPair) += e_total;
    if (ctx.stress_requested)
        forces.virial().flush_to(f.meta.get(kStress));
}

void EAM::destroy(const cpu::DestroyContext& /*ctx*/)
{
    std::vector<Sums>().swap(sums_);
    std::vector<Response>().swap(response_);
    rho_.clear();
    dF_.clear();
    rho_threads_.clear();
}

} // namespace ATV::cpu
