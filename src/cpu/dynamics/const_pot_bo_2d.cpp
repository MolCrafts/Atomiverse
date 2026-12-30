#include "atomiverse/core/ewald_2d.h"
#include "atomiverse/cpu/dynamics/charge_packer.h"
#include "atomiverse/cpu/dynamics/const_pot_bo.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

#include <algorithm>
#include <numeric>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ATV::cpu::md
{
ConstPotBO::ConstPotBO(double eta, double alpha, double cutoff, double accuracy) : ConstPotBO(eta)
{
    longrange::internal::validate_split(alpha, cutoff, accuracy);
    alpha_ = alpha;
    cutoff_ = cutoff;
    accuracy_ = accuracy;
    neutrality_ = ATV::md::ElectrodeNeutrality::System;
}

// H = I - vv^T/(m+sqrt(m)), v = ones + sqrt(m) e_last.
// The first m-1 columns of H span the neutral subspace orthonormally.
void ConstPotBO::reflect_(double* x) const
{
    int m = n_electrode();
    double r = std::sqrt(m);
    double sum = r * x[m - 1];
    for (int i = 0; i < m; ++i)
        sum += x[i];
    sum /= m + r;
    for (int i = 0; i < m; ++i)
        x[i] -= sum;
    x[m - 1] -= r * sum;
}
void ConstPotBO::project_slab_(double* matrix, double* scratch) const
{
    size_t m = Q_.size();
    double r = std::sqrt(m);
    double scale = m + r;
    double sum = 0;
    for (size_t i = 0; i < m; ++i)
    {
        double t = r * A_[i * m + m - 1];
        for (size_t j = 0; j < m; ++j)
            t += A_[i * m + j];
        scratch[i] = t / scale;
        sum += scratch[i];
    }
    sum = (sum + r * scratch[m - 1]) / scale;
    for (size_t i = 0; i < m - 1; ++i)
    {
        for (size_t j = 0; j < m - 1; ++j)
            matrix[i * (m - 1) + j] = A_[i * m + j] - scratch[i] - scratch[j] + sum;
    }
}

void ConstPotBO::prepare_slab_(const Frame& frame)
{
    lx_ = frame.box.length(0);
    ly_ = frame.box.length(1);
    longrange::internal::validate_slab(frame.box.is_orthorhombic(), frame.nlocal(), lx_, ly_, frame.box.length(2), 0);
    auto& slab = slab_.emplace(lx_, ly_, alpha_, cutoff_, accuracy_, std::ranges::min(eta_vec_));
    int blocks = 1;
#ifdef _OPENMP
    blocks = std::min(omp_get_max_threads(), frame.nlocal());
#endif
    partials_.resize(blocks);
    for (auto& p : partials_)
        p.forces.resize(frame.nlocal());
    positions_.resize(frame.nlocal());
    widths_.resize(frame.nlocal());
    cached_sites_.resize(Q_.size());
    // Append whole mixed rows to the fixed triangular electrode table.
    // Bound the extra storage even when the liquid is much larger than the plates.
    constexpr size_t budget = (512u << 20) / sizeof(electrodes::internal::SlabPair);
    const size_t m = Q_.size();
    const size_t ions = positions_.size() - m;
    const size_t rows = ions != 0 ? std::min(m, budget / ions) : 0;
    site_pairs_.resize(m * (m + 1) / 2 + rows * ions);
    A_work_.resize(A_.size());
    matrix_ready_ = false;
    refresh_slab_(frame, slab);
}

void ConstPotBO::refresh_slab_(const Frame& frame, const Kernel& slab)
{
    if (!frame.box.is_orthorhombic() || frame.box.length(0) != lx_ || frame.box.length(1) != ly_ ||
        static_cast<size_t>(frame.nlocal()) != positions_.size())
    {
        throw std::invalid_argument("ConstPotBO: rebuild slab after changing "
                                    "the planar cell or atom count");
    }
    auto x = frame.span(kAtom_x);
    auto y = frame.span(kAtom_y);
    auto z = frame.span(kAtom_z);
    auto image = frame.span(kAtom_image);
    auto q = frame.span(kAtom_charge);
    std::ranges::fill(widths_, 0.0);
    for (size_t i = 0; i < Q_.size(); ++i)
        widths_[elec_atoms_[i]] = eta_vec_[i];
    bool rebuild = !matrix_ready_ || rebuild_matrix_every_step_;
    neutrality_target_ = 0;
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        positions_[i] = {x[i], y[i], z[i] + frame.box.cell()(2, 2) * image(i, 2)};
        if (!std::isfinite(x[i] + y[i] + positions_[i][2] + q[i]))
            throw std::invalid_argument("ConstPotBO: nonfinite slab data");
        if (widths_[i] == 0)
            neutrality_target_ -= q[i];
    }
    const int m = n_electrode();
    for (int i = 0; i < m; ++i)
    {
        auto p = positions_[elec_atoms_[i]];
        rebuild |= cached_sites_[i] != p;
        cached_sites_[i] = p;
    }
    if (!rebuild)
        return;
    // Only two point charges can coincide, and electrode sites are Gaussians.
#ifdef _OPENMP
// NOLINTNEXTLINE(openmp-exception-escape): pair() throws for two point charges only
#pragma omp parallel for schedule(dynamic) if (m > 16)
#endif
    for (int i = 0; i < m; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            auto& pair = site_pairs_[static_cast<size_t>(i) * (i + 1) / 2 + j];
            pair = slab.pair(cached_sites_[i], cached_sites_[j], eta_vec_[i], eta_vec_[j], i == j);
            A_[static_cast<size_t>(i) * m + j] = A_[static_cast<size_t>(j) * m + i] = qqrd2e_ * pair.value;
        }
    }
    add_thomas_fermi_(frame);
    if (m > 1)
    {
        project_slab_(A_work_.data(), cg_r_.data());
        if (!use_cg_())
        {
            int n = m - 1;
            int info = 0;
            dpotrf_("L", &n, A_work_.data(), &n, &info);
            if (info != 0)
                throw std::runtime_error("ConstPotBO: singular neutral slab elastance");
        }
    }
    ++matrix_generation_;
    matrix_ready_ = true;
}

void ConstPotBO::launch_slab_(const LaunchContext& ctx, const Kernel& slab, bool use_history)
{
    last_used_predictor_ = false;
    refresh_slab_(ctx.frame, slab);
    solve_slab_(ctx.frame, slab, use_history);
    write_charges_(ctx.frame);
    ChargePacker::forward(ctx);
    slab_forces_(ctx, slab);
    if (use_history)
        aspc_.record(Q_);
}

size_t ConstPotBO::cached_mixed_rows_(size_t ions) const
{
    const size_t m = Q_.size();
    return ions != 0 ? (site_pairs_.size() - m * (m + 1) / 2) / ions : 0;
}

void ConstPotBO::solve_slab_(const Frame& frame, const Kernel& slab, bool use_history)
{
    const StorageReal* q = frame.span(kAtom_charge);
    const int m = n_electrode();
    const int count = frame.nlocal();
    const double mean = neutrality_target_ / m;
    // The neutral projection removes any common voltage. Center the field
    // before projecting so a distant image cannot swamp the potential drop.
    const double ez = field_units_(Ez_);
    const double z0 = cached_sites_.front()[2];
    const double reference = ez * z0;
    const size_t ions = count - m;
    const size_t triangle = static_cast<size_t>(m) * (m + 1) / 2;
    const size_t cached = cached_mixed_rows_(ions);
    auto* mixed = site_pairs_.data() + triangle;
#ifdef _OPENMP
// NOLINTNEXTLINE(openmp-exception-escape): pair() throws for two point charges only
#pragma omp parallel for if (m > 16)
#endif
    for (int i = 0; i < m; ++i)
    {
        b_[i] = 0;
        size_t ion = 0;
        for (int j = 0; j < count; ++j)
        {
            if (widths_[j] != 0)
                continue;
            const auto pair = slab.pair(cached_sites_[i], positions_[j], eta_vec_[i], 0, false);
            b_[i] += qqrd2e_ * q[j] * pair.value;
            if (static_cast<size_t>(i) < cached)
                mixed[i * ions + ion++] = pair;
        }
        Q_[i] = psi_vec_[i] - b_[i] + ez * (cached_sites_[i][2] - z0);
        for (int j = 0; j < m; ++j)
            Q_[i] -= mean * A_[static_cast<size_t>(i) * m + j];
    }
    reflect_(Q_.data());
    Q_.back() = 0;
    int iterations = 0;
    int n = m - 1;
    bool predicted = false;
    if (n > 0 && use_cg_())
    {
        // A zero reduced RHS already gives the exact uniform solution.
        if (std::ranges::any_of(Q_, [](double value) { return value != 0.0; }))
        {
            predicted = use_history && aspc_.predict(aspc_record_);
            if (predicted)
            {
                // Orthogonal projection onto sum(g) = target, then y = Z^T(g - Q0).
                const double sum = std::accumulate(aspc_record_.begin(), aspc_record_.end(), 0.0);
                const double shift = (neutrality_target_ - sum) / m;
                for (int i = 0; i < m; ++i)
                {
                    aspc_record_[i] += shift;
                    cg_guess_[i] = aspc_record_[i] - mean;
                }
                reflect_(cg_guess_.data());
                cg_guess_.back() = 0;
            }
            iterations = cg_solve_(A_work_, n, Q_, cg_guess_, !predicted);
            std::copy_n(cg_guess_.begin(), n, Q_.begin());
        }
    }
    else if (n > 0)
    {
        int one = 1;
        int info = 0;
        dpotrs_("L", &n, &one, A_work_.data(), &n, Q_.data(), &n, &info);
        if (info != 0)
            throw std::runtime_error("ConstPotBO: neutral slab solve failed");
    }
    reflect_(Q_.data());
    std::ranges::fill(total_Q_, 0.0);
    for (int i = 0; i < m; ++i)
    {
        Q_[i] += mean;
        total_Q_[elec_group_[i]] += Q_[i];
    }
    offset_ = residual_ = projected_error_ = 0;
    for (int i = 0; i < m; ++i)
    {
        double e = b_[i] - psi_vec_[i] - ez * (cached_sites_[i][2] - z0);
        for (int j = 0; j < m; ++j)
            e += A_[static_cast<size_t>(i) * m + j] * Q_[j];
        if (!std::isfinite(e) || !std::isfinite(e - reference))
            throw std::runtime_error("ConstPotBO: nonfinite slab solution");
        cg_r_[i] = e;
        residual_ = std::max(residual_, std::abs(e - reference));
        offset_ += e / m;
    }
    for (int i = 0; i < m; ++i)
        projected_error_ = std::max(projected_error_, std::abs(cg_r_[i] - offset_));
    offset_ -= reference;
    if (neutrality_residual() > 1e-12 || projected_error_ > kSlabPotentialTolerance)
        throw std::runtime_error("ConstPotBO: unsatisfied slab constraints");
    last_iters_ = iterations;
    last_used_predictor_ = predicted;
}

void ConstPotBO::slab_forces_(const LaunchContext& ctx, const Kernel& slab)
{
    auto& frame = ctx.frame;
    const StorageReal* q = frame.span(kAtom_charge);
    const int count = frame.nlocal();
    // Disjoint row stripes with private force buffers avoid atomics on the
    // electrodes. Point overlap errors are reported outside the OpenMP region.
    const int blocks = static_cast<int>(partials_.size());
    bool overlap = false;
#ifdef _OPENMP
// NOLINTNEXTLINE(openmp-exception-escape): the block catches the one exception that pair() throws
#pragma omp parallel for reduction(|| : overlap) num_threads(blocks) if (blocks > 1)
#endif
    for (int block = 0; block < blocks; ++block)
    {
        try
        {
            slab_block_(partials_[block], block, blocks, q, count, slab, ctx.forces_requested);
        }
        catch (const std::invalid_argument&)
        {
            overlap = true;
        }
    }
    if (overlap)
        throw std::invalid_argument("ConstPotBO: coincident point ions");
    PairTotals totals;
    AccReal* fx = frame.span(kAtom_fx);
    AccReal* fy = frame.span(kAtom_fy);
    AccReal* fz = frame.span(kAtom_fz);
    for (const auto& part : partials_)
    {
        totals.energy += part.energy;
        for (int c = 0; c < 6; ++c)
            totals.virial.v[c] += part.virial[c];
        if (ctx.forces_requested)
        {
            for (int i = 0; i < count; ++i)
            {
                fx[i] += part.forces[i][0];
                fy[i] += part.forces[i][1];
                fz[i] += part.forces[i][2];
            }
        }
    }
    totals.flush_to(ctx);
}

void ConstPotBO::slab_block_(SlabPartial& part, int block, int blocks, const StorageReal* q, int count,
                             const Kernel& slab, bool forces) const
{
    const int m = n_electrode();
    const size_t ions = count - m;
    const size_t cached = cached_mixed_rows_(ions);
    const auto* mixed = site_pairs_.data() + static_cast<size_t>(m) * (m + 1) / 2;
    part.energy = 0;
    part.virial.fill(0);
    std::ranges::fill(part.forces, Kernel::Position{});
    const auto add = [&](int i, int j, const electrodes::internal::SlabPair& p) {
        const double w = qqrd2e_ * q[i] * q[j] * (i == j ? .5 : 1);
        part.energy += w * p.value;
        for (int c = 0; c < 6; ++c)
            part.virial[c] += w * p.virial[c];
        if (i != j && forces)
        {
            for (int c = 0; c < 3; ++c)
            {
                part.forces[i][c] += w * p.force[c];
                part.forces[j][c] -= w * p.force[c];
            }
        }
    };
    for (int i = block; i < m; i += blocks)
    {
        for (int j = 0; j <= i; ++j)
            add(elec_atoms_[i], elec_atoms_[j], site_pairs_[static_cast<size_t>(i) * (i + 1) / 2 + j]);
    }
    // Consume each mixed row in the same orientation and ion order as b.
    for (int i = block; ions != 0 && i < m; i += blocks)
    {
        size_t ion = 0;
        for (int j = 0; j < count; ++j)
        {
            if (widths_[j] != 0)
                continue;
            add(elec_atoms_[i], j,
                static_cast<size_t>(i) < cached ? mixed[i * ions + ion++]
                                                : slab.pair(cached_sites_[i], positions_[j], eta_vec_[i], 0, false));
        }
    }
    for (int i = block; i < count; i += blocks)
    {
        if (widths_[i] != 0)
            continue;
        for (int j = 0; j <= i; ++j)
        {
            if (widths_[j] == 0)
                add(i, j, slab.pair(positions_[i], positions_[j], 0, 0, i == j));
        }
    }
}
} // namespace ATV::cpu::md
