/// @file src/cpu/longrange/ewald.cpp
/// @brief Reciprocal-space Ewald summation — Frame/MPI wrapper over EwaldSum.
#include "atomiverse/cpu/longrange/ewald.h"
#include "internal/periodicity.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/longrange/ewald_columns.h"
#include "atomiverse/cpu/longrange/slab_corr.h"

#ifdef ATV_HAS_MPI
#include <mpi.h>

#include "atomiverse/cpu/communication/domain.h"
#endif

namespace ATV::cpu
{

KSpaceEwald::KSpaceEwald(double alpha, double accuracy, bool per_atom) : sum_(alpha, accuracy), per_atom_(per_atom) {}

double KSpaceEwald::recommend_alpha(double cutoff, double accuracy)
{
    return longrange::EwaldSum::recommend_alpha(cutoff, accuracy);
}

void KSpaceEwald::set_slab_factor(std::optional<double> factor)
{
    if (factor && per_atom_)
        throw std::invalid_argument("KSpaceEwald: per-atom output requires a 3D cell without slab correction");
    if (factor && !(std::isfinite(*factor) && *factor > 1))
        throw std::invalid_argument("KSpaceEwald: slab factor must be finite and > 1, or std::nullopt for a 3D cell");
    // The wave vectors along z depend on the factor.
    if (factor != slab_factor_)
        have_kvectors_ = false;
    slab_factor_ = factor;
}

void KSpaceEwald::ensure_kvectors(const cpu::Frame& frame, bool initial_build)
{
    const auto& box = frame.box;
    if (have_kvectors_ && box_identity_ == &box && box.revision() == cell_revision_)
        return;

    Mat3 inv = box.inv_cell();
    if (slab_factor_)
    {
        if (!box.is_orthorhombic())
            throw std::invalid_argument("KSpaceEwald: slab correction requires an orthorhombic box");
        // unitk_z = 2π / (Lz * f)  ⇔  scale row 2 of inv_cell by 1/f
        // (EwaldSum::rebuild forms b_i from row i of inv_cell).
        const double inv_f = 1.0 / *slab_factor_;
        for (int r = 0; r < 3; ++r)
            inv(2, r) *= inv_f;
    }

    const bool table_grew = sum_.rebuild(inv);
    const std::size_t nk = sum_.size();
    const bool capacity_grows = table_grew || sr_.capacity() < nk || si_.capacity() < nk;
    if (sr_.capacity() < nk)
        sr_.reserve(nk);
    if (si_.capacity() < nk)
        si_.reserve(nk);
    if (have_kvectors_ && !initial_build)
    {
        if (capacity_grows)
        {
            note_capacity_rebuild();
        }
        else
        {
            note_cell_refresh();
        }
    }

    sr_.resize(nk);
    si_.resize(nk);
    std::ranges::fill(sr_, 0.0);
    std::ranges::fill(si_, 0.0);
    box_identity_ = &box;
    cell_revision_ = box.revision();
    have_kvectors_ = true;
}

void KSpaceEwald::build(const BuildContext& ctx)
{
    longrange::internal::require_periodicity(ctx.frame.box, slab_active());
    if (per_atom_)
    {
        if (cpu::multi_rank_dd(ctx.runtime))
            throw std::invalid_argument("KSpaceEwald: per-atom output requires a local Frame");
        auto& atoms = ctx.frame.block("atoms");
        for (const auto& key : kAtomEwald)
        {
            const auto it = atoms.columns().find(key.key);
            if (it == atoms.columns().end())
            {
                atoms.insert(key.key, kEwaldColumn);
            }
            else
            {
                const auto spec = it->second.spec();
                if (spec.dtype != key.dtype || spec.cols != 1 || spec.wire_id != key.wire_id ||
                    (spec.flags & kEwaldColumn.flags) != kEwaldColumn.flags)
                    throw std::invalid_argument(std::string("KSpaceEwald: incompatible output column ") + key.key);
            }
        }
    }
    note_build();
    ensure_kvectors(ctx.frame, true);
    sum_.resize_phases(ctx.frame.nlocal(), phases_);
}

void KSpaceEwald::compute(const LaunchContext& ctx)
{
    sum_.set_qqrd2e(ctx.runtime.units.coulomb_constant());
    auto& f = ctx.frame;
    ensure_kvectors(f, false);
#ifdef ATV_HAS_MPI
    const int ng = static_cast<int>(sum_.size());
    const auto* dd = ctx.runtime.md.dd;
#endif
    const bool mpi = cpu::multi_rank_dd(ctx.runtime);
    const int n_local = f.nlocal();
    const bool first_rank = !mpi || ctx.runtime.mpi_rank == 0;

    const StorageReal* __restrict x = f.span(kAtom_x);
    const StorageReal* __restrict y = f.span(kAtom_y);
    const StorageReal* __restrict z = f.span(kAtom_z);
    const StorageReal* __restrict q = std::as_const(f).span(kAtom_charge);
    AccReal* __restrict sp_fx = f.span(kAtom_fx);
    AccReal* __restrict sp_fy = f.span(kAtom_fy);
    AccReal* __restrict sp_fz = f.span(kAtom_fz);

    // Physical volume vs extended slab volume for k-space.
    const double vol_phys = f.box.volume();
    const double vol = vol_phys * slab_factor_.value_or(1);
    const double zprd_slab = f.box.length(2) * slab_factor_.value_or(1);

    // ── Partial structure factor S(k) over owned atoms ─────────────────
    sum_.phases(x, y, z, n_local, phases_);
    sum_.structure_factor(phases_, q, n_local, sr_.data(), si_.data());

#ifdef ATV_HAS_MPI
    if (mpi)
    {
        MPI_Allreduce(MPI_IN_PLACE, sr_.data(), ng, MPI_DOUBLE, MPI_SUM, dd->cart_comm);
        MPI_Allreduce(MPI_IN_PLACE, si_.data(), ng, MPI_DOUBLE, MPI_SUM, dd->cart_comm);
    }
#endif

    // ── Reciprocal forces on owned atoms from global S(k) ──────────────
    std::array<std::span<AccReal>, kAtomEwald.size()> sites{};
    if (per_atom_)
    {
        for (std::size_t d = 0; d < sites.size(); ++d)
            sites[d] = std::span(f.span(kAtomEwald[d]).data(), n_local);
    }
    if (ctx.forces_requested || per_atom_)
    {
        sum_.add_forces(phases_, q, n_local, vol, sr_.data(), si_.data(), ctx.forces_requested ? sp_fx : nullptr,
                        ctx.forces_requested ? sp_fy : nullptr, ctx.forces_requested ? sp_fz : nullptr, sites);
    }

    // ── Self energy (partitions across ranks: owned atoms only) ────────
    double qsq_local = 0.0;
    double q_local = 0.0;
    for (int i = 0; i < n_local; ++i)
    {
        qsq_local += q[i] * q[i];
        q_local += q[i];
    }
    if (per_atom_)
    {
        // The background share is proportional to q_i Q, also defined at Q = 0.
        const double self = sum_.self_energy(1.);
        const double background = sum_.net_charge_energy(1., vol) * q_local;
        for (int i = 0; i < n_local; ++i)
            sites[0][i] += q[i] * (self * q[i] + background);
    }
    const double e_self = sum_.self_energy(qsq_local);
    f.meta.get(kEnergy) += e_self;
    f.meta.get(kEnergyPair) += e_self;

    // ── Slab dipole partials (always computed when slab is on) ─────────
    double mz_local = 0.0;
    double mz_r2_local = 0.0;
    if (slab_active())
    {
        longrange::slab_dipole_partial(q, z, n_local, mz_local, q_local, mz_r2_local);
        // q_local already summed above; re-sum only mz fields. q_local from
        // the charge loop above is still correct — slab_dipole_partial also
        // wrote q_local, same value.
    }

    // ── Reciprocal + net-charge + slab: rank 0 owns global energy ──────
    if (first_rank)
    {
        double e_recip = 0;
        double stress[6];
        sum_.reciprocal_energy_virial(sr_.data(), si_.data(), vol, e_recip, stress);

        double q_total = q_local;
        double mz = mz_local;
        double mz_r2 = mz_r2_local;
#ifdef ATV_HAS_MPI
        if (mpi)
        {
            MPI_Allreduce(MPI_IN_PLACE, &q_total, 1, MPI_DOUBLE, MPI_SUM, dd->cart_comm);
            if (slab_active())
            {
                MPI_Allreduce(MPI_IN_PLACE, &mz, 1, MPI_DOUBLE, MPI_SUM, dd->cart_comm);
                MPI_Allreduce(MPI_IN_PLACE, &mz_r2, 1, MPI_DOUBLE, MPI_SUM, dd->cart_comm);
            }
        }
#endif
        const double e_net = sum_.net_charge_energy(q_total, vol);

        double e_slab = 0.0;
        if (slab_active())
        {
            e_slab =
                longrange::slab_corr_energy(mz, q_total, mz_r2, vol, zprd_slab, ctx.runtime.units.coulomb_constant());
            // Slab forces: every rank must apply using the *global* Mz.
            // Publish globals via a second pass on non-root below — here we
            // apply on rank 0's owned atoms; other ranks apply after the
            // collective that mirrors q_total/mz (see else branch).
            if (ctx.forces_requested)
            {
                longrange::slab_corr_add_forces(q, z, n_local, mz, q_total, vol, ctx.runtime.units.coulomb_constant(),
                                                sp_fz);
            }
        }

        f.meta.get(kEnergy) += e_recip + e_net + e_slab;
        f.meta.get(kEnergyPair) += e_recip + e_net + e_slab;
        if (ctx.stress_requested)
        {
            f.meta.get(kStress)[0] += stress[0] + e_net + e_slab;
            f.meta.get(kStress)[1] += stress[1] + e_net + e_slab;
            f.meta.get(kStress)[2] += stress[2] + e_net - e_slab;
            f.meta.get(kStress)[3] += stress[3];
            f.meta.get(kStress)[4] += stress[4];
            f.meta.get(kStress)[5] += stress[5];
        }
    }
#ifdef ATV_HAS_MPI
    else if (mpi)
    {
        // Non-root ranks must still participate in the net-charge / dipole
        // Allreduce to match the collective issued on rank 0.
        double q_total = q_local;
        MPI_Allreduce(MPI_IN_PLACE, &q_total, 1, MPI_DOUBLE, MPI_SUM, dd->cart_comm);
        if (slab_active())
        {
            double mz = mz_local;
            double mz_r2 = mz_r2_local;
            MPI_Allreduce(MPI_IN_PLACE, &mz, 1, MPI_DOUBLE, MPI_SUM, dd->cart_comm);
            MPI_Allreduce(MPI_IN_PLACE, &mz_r2, 1, MPI_DOUBLE, MPI_SUM, dd->cart_comm);
            if (ctx.forces_requested)
                longrange::slab_corr_add_forces(q, z, n_local, mz, q_total, vol, ctx.runtime.units.coulomb_constant(),
                                                sp_fz);
        }
    }
#endif
}

void KSpaceEwald::add_curvature(const LaunchContext& ctx, const CurvatureRows& rows)
{
    if (cpu::multi_rank_dd(ctx.runtime))
    {
        throw std::runtime_error("KSpaceEwald: curvature under spatial decomposition is not "
                                 "supported");
    }
    if (slab_active())
    {
        throw std::runtime_error("KSpaceEwald: curvature with the slab correction is not "
                                 "supported");
    }
    sum_.set_qqrd2e(ctx.runtime.units.coulomb_constant());
    const Frame& f = ctx.frame;
    ensure_kvectors(f, false);
    const int n = f.nlocal();
    const StorageReal* x = f.span(kAtom_x).data();
    const StorageReal* y = f.span(kAtom_y).data();
    const StorageReal* z = f.span(kAtom_z).data();
    const StorageReal* q = std::as_const(f).span(kAtom_charge).data();
    const std::size_t nk = sum_.size();
    tr_.resize(nk);
    ti_.resize(nk);
    sum_.phases(x, y, z, n, phases_);
    sum_.structure_factor(phases_, q, n, sr_.data(), si_.data());
    sum_.directional_factor(phases_, q, rows.ux, rows.uy, rows.uz, n, tr_.data(), ti_.data());
    sum_.add_curvature(phases_, q, rows.ux, rows.uy, rows.uz, n, f.box.volume(), sr_.data(), si_.data(), tr_.data(),
                       ti_.data(), rows.hx, rows.hy, rows.hz, rows.lap, rows.gx, rows.gy, rows.gz);
}

void KSpaceEwald::destroy(const DestroyContext& /*ctx*/)
{
    sum_.clear();
    phases_ = longrange::EwaldPhases{};
    std::vector<double>().swap(sr_);
    std::vector<double>().swap(si_);
    std::vector<double>().swap(tr_);
    std::vector<double>().swap(ti_);
    box_identity_ = nullptr;
    cell_revision_ = 0;
    have_kvectors_ = false;
}

std::size_t KSpaceEwald::memory_bytes() const
{
    return sum_.memory_bytes() + phases_.memory_bytes() +
           (sr_.capacity() + si_.capacity() + tr_.capacity() + ti_.capacity()) * sizeof(double);
}

} // namespace ATV::cpu
