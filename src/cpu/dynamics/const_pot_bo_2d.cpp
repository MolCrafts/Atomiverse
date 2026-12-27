#include "atomiverse/core/ewald_2d.h"
#include "atomiverse/cpu/dynamics/charge_packer.h"
#include "atomiverse/cpu/dynamics/const_pot_bo.h"
#include "atomiverse/cpu/potentials/pair_loop.h"

#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" void dpotrf_(const char*, const int*, double*, const int*, int*);
extern "C" void dpotrs_(const char*, const int*, const int*, const double*,
                        const int*, double*, const int*, int*);

namespace ATV::cpu::md {
ConstPotBO::ConstPotBO(double width, double alpha, double cutoff,
                       double accuracy)
    : ConstPotBO(width) {
    longrange::internal::validate_split(alpha, cutoff, accuracy);
    alpha_ = alpha;
    cutoff_ = cutoff;
    accuracy_ = accuracy;
    global_electroneutrality = true;
}

// H = I - vv^T/(m+sqrt(m)), v = ones + sqrt(m) e_last.
// The first m-1 columns of H span the neutral subspace orthonormally.
void ConstPotBO::reflect_(double* x) const {
    int m = n_electrode();
    double r = std::sqrt(m), sum = r * x[m - 1];
    for (int i = 0; i < m; ++i)
        sum += x[i];
    sum /= m + r;
    for (int i = 0; i < m; ++i)
        x[i] -= sum;
    x[m - 1] -= r * sum;
}
void ConstPotBO::project_slab_(double* matrix, double* scratch) const {
    size_t m = Q_.size();
    double r = std::sqrt(m), scale = m + r, sum = 0;
    for (size_t i = 0; i < m; ++i) {
        double t = r * A_[i * m + m - 1];
        for (size_t j = 0; j < m; ++j)
            t += A_[i * m + j];
        scratch[i] = t / scale;
        sum += scratch[i];
    }
    sum = (sum + r * scratch[m - 1]) / scale;
    for (size_t i = 0; i < m - 1; ++i)
        for (size_t j = 0; j < m - 1; ++j)
            matrix[i * (m - 1) + j] =
                A_[i * m + j] - scratch[i] - scratch[j] + sum;
}

void ConstPotBO::prepare_slab_(const Frame& frame) {
    if (!electroneutrality || !global_electroneutrality || !constrained_.empty()
        || use_cg || predictor_order || xy_image_range || write_electrode_forces
        || Ex || Ey || Ez || l_tf || site_density || !site_volume.empty())
        throw std::invalid_argument(
            "ConstPotBO: slab requires dense constant potential, global "
            "neutrality and no finite-cell options");
    lx_ = frame.box.length(0);
    ly_ = frame.box.length(1);
    longrange::internal::validate_slab(frame.box.is_orthorhombic(),
                                       frame.nlocal(), lx_, ly_,
                                       frame.box.length(2), 0);
    slab_.emplace(lx_, ly_, alpha_, cutoff_, accuracy_,
                  *std::min_element(eta_vec_.begin(), eta_vec_.end()));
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
    constexpr size_t budget =
        (512u << 20) / sizeof(electrodes::internal::SlabPair);
    const size_t m = Q_.size(), ions = positions_.size() - m;
    const size_t rows = ions ? std::min(m, budget / ions) : 0;
    site_pairs_.resize(m * (m + 1) / 2 + rows * ions);
    A_work_.resize(A_.size());
    matrix_ready_ = false;
    refresh_slab_(frame);
}

void ConstPotBO::refresh_slab_(const Frame& frame) {
    if (!frame.box.is_orthorhombic() || frame.box.length(0) != lx_
        || frame.box.length(1) != ly_
        || size_t(frame.nlocal()) != positions_.size())
        throw std::invalid_argument("ConstPotBO: rebuild slab after changing "
                                    "the planar cell or atom count");
    auto x = frame.span(kAtom_x), y = frame.span(kAtom_y),
         z = frame.span(kAtom_z);
    auto image = frame.span(kAtom_image);
    auto q = frame.span(kAtom_charge);
    std::fill(widths_.begin(), widths_.end(), 0);
    for (size_t i = 0; i < Q_.size(); ++i)
        widths_[elec_atoms_[i]] = eta_vec_[i];
    bool rebuild = !matrix_ready_ || rebuild_matrix_every_step;
    neutrality_target_ = 0;
    for (int i = 0; i < frame.nlocal(); ++i) {
        positions_[i] = {x[i], y[i],
                         z[i] + frame.box.cell()(2, 2) * image(i, 2)};
        if (!std::isfinite(x[i] + y[i] + positions_[i][2] + q[i]))
            throw std::invalid_argument("ConstPotBO: nonfinite slab data");
        if (!widths_[i])
            neutrality_target_ -= q[i];
    }
    const int m = n_electrode();
    for (int i = 0; i < m; ++i) {
        auto p = positions_[elec_atoms_[i]];
        rebuild |= cached_sites_[i] != p;
        cached_sites_[i] = p;
    }
    if (!rebuild)
        return;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if (m > 16)
#endif
    for (int i = 0; i < m; ++i)
        for (int j = 0; j <= i; ++j) {
            auto& pair = site_pairs_[size_t(i) * (i + 1) / 2 + j];
            pair = slab_->pair(cached_sites_[i], cached_sites_[j], eta_vec_[i],
                               eta_vec_[j], i == j);
            A_[size_t(i) * m + j] = A_[size_t(j) * m + i] =
                qqrd2e_ * pair.value;
        }
    if (m > 1) {
        project_slab_(A_work_.data(), cg_r_.data());
        int n = m - 1, info;
        dpotrf_("L", &n, A_work_.data(), &n, &info);
        if (info)
            throw std::runtime_error(
                "ConstPotBO: singular neutral slab elastance");
    }
    ++matrix_generation_;
    matrix_ready_ = true;
}

void ConstPotBO::launch_slab_(const LaunchContext& ctx) {
    auto& frame = ctx.frame;
    refresh_slab_(frame);
    auto q = frame.span(kAtom_charge);
    const int m = n_electrode(), count = frame.nlocal();
    const double mean = neutrality_target_ / m;
    const size_t ions = count - m;
    const size_t triangle = size_t(m) * (m + 1) / 2;
    const size_t cached = ions ? (site_pairs_.size() - triangle) / ions : 0;
    auto* mixed = site_pairs_.data() + triangle;
#ifdef _OPENMP
#pragma omp parallel for if (m > 16)
#endif
    for (int i = 0; i < m; ++i) {
        b_[i] = 0;
        size_t ion = 0;
        for (int j = 0; j < count; ++j)
            if (!widths_[j]) {
                auto pair = slab_->pair(cached_sites_[i], positions_[j],
                                        eta_vec_[i], 0, false);
                b_[i] += qqrd2e_ * q[j] * pair.value;
                if (size_t(i) < cached)
                    mixed[i * ions + ion++] = pair;
            }
        Q_[i] = psi_vec_[i] - b_[i];
        for (int j = 0; j < m; ++j)
            Q_[i] -= mean * A_[size_t(i) * m + j];
    }
    reflect_(Q_.data());
    Q_.back() = 0;
    if (m > 1) {
        int n = m - 1, one = 1, info;
        dpotrs_("L", &n, &one, A_work_.data(), &n, Q_.data(), &n, &info);
        if (info)
            throw std::runtime_error("ConstPotBO: neutral slab solve failed");
    }
    reflect_(Q_.data());
    std::fill(total_Q_.begin(), total_Q_.end(), 0);
    for (int i = 0; i < m; ++i) {
        Q_[i] += mean;
        total_Q_[elec_group_[i]] += Q_[i];
    }
    offset_ = residual_ = projected_error_ = 0;
    for (int i = 0; i < m; ++i) {
        double e = b_[i] - psi_vec_[i];
        for (int j = 0; j < m; ++j)
            e += A_[size_t(i) * m + j] * Q_[j];
        if (!std::isfinite(e))
            throw std::runtime_error("ConstPotBO: nonfinite slab solution");
        cg_r_[i] = e;
        residual_ = std::max(residual_, std::abs(e));
        offset_ += e / m;
    }
    for (int i = 0; i < m; ++i)
        projected_error_ =
            std::max(projected_error_, std::abs(cg_r_[i] - offset_));
    if (neutrality_residual() > 1e-12 || projected_error_ > 1e-12)
        throw std::runtime_error("ConstPotBO: unsatisfied slab constraints");
    write_charges_(frame);
    ChargePacker::forward(ctx);
    PairTotals totals;
    auto fx = frame.span(kAtom_fx), fy = frame.span(kAtom_fy),
         fz = frame.span(kAtom_fz);
    // Disjoint row stripes with private force buffers avoid atomics on the
    // electrodes. Point overlap errors are reported outside the OpenMP region.
    const int blocks = static_cast<int>(partials_.size());
    bool overlap = false;
#ifdef _OPENMP
#pragma omp parallel for reduction(|| : overlap)                               \
    num_threads(blocks) if (blocks > 1)
#endif
    for (int block = 0; block < blocks; ++block) {
        auto& part = partials_[block];
        part.energy = 0;
        part.virial.fill(0);
        std::fill(part.forces.begin(), part.forces.end(), Kernel::Position{});
        auto add = [&](int i, int j, const electrodes::internal::SlabPair& p) {
            double w = qqrd2e_ * q[i] * q[j] * (i == j ? .5 : 1);
            part.energy += w * p.value;
            for (int c = 0; c < 6; ++c)
                part.virial[c] += w * p.virial[c];
            if (i != j && ctx.forces_requested)
                for (int c = 0; c < 3; ++c) {
                    part.forces[i][c] += w * p.force[c];
                    part.forces[j][c] -= w * p.force[c];
                }
        };
        for (int i = block; i < m; i += blocks)
            for (int j = 0; j <= i; ++j)
                add(elec_atoms_[i], elec_atoms_[j],
                    site_pairs_[size_t(i) * (i + 1) / 2 + j]);
        // Consume each mixed row in the same orientation and ion order as b.
        for (int i = block; ions && i < m; i += blocks) {
            size_t ion = 0;
            for (int j = 0; j < count; ++j)
                if (!widths_[j])
                    add(elec_atoms_[i], j,
                        size_t(i) < cached
                            ? mixed[i * ions + ion++]
                            : slab_->pair(cached_sites_[i], positions_[j],
                                          eta_vec_[i], 0, false));
        }
        try {
            for (int i = block; i < count; i += blocks)
                if (!widths_[i])
                    for (int j = 0; j <= i; ++j)
                        if (!widths_[j])
                            add(i, j,
                                slab_->pair(positions_[i], positions_[j], 0, 0,
                                            i == j));
        } catch (const std::invalid_argument&) {
            overlap = true;
        }
    }
    if (overlap)
        throw std::invalid_argument("ConstPotBO: coincident point ions");
    for (const auto& part : partials_) {
        totals.energy += part.energy;
        for (int c = 0; c < 6; ++c)
            totals.virial.v[c] += part.virial[c];
        if (ctx.forces_requested)
            for (int i = 0; i < count; ++i) {
                fx[i] += part.forces[i][0];
                fy[i] += part.forces[i][1];
                fz[i] += part.forces[i][2];
            }
    }
    totals.flush_to(ctx);
}
} // namespace ATV::cpu::md
