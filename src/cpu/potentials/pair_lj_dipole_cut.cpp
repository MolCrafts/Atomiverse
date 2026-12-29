/// @file cpu/potentials/pair_lj_dipole_cut.cpp
/// @brief Truncated monopole and dipole expansion of the Coulomb Green function.
#include "atomiverse/cpu/potentials/pair_lj_dipole_cut.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu
{
PairLJDipoleCut::PairLJDipoleCut(std::vector<LJTypeCoeff> coeffs, double cut_lj, std::optional<double> cut_coul)
    : PairPotential(cut_lj), table_(std::move(coeffs), cut_lj), cut_coul_(cut_coul.value_or(cut_lj))
{
    if (!(cut_coul_ > 0) || !std::isfinite(cut_coul_))
        throw std::invalid_argument("PairLJDipoleCut requires a positive finite electrostatic cutoff");
    set_pair_cutoff_(std::max(table_.max_cutoff(), cut_coul_));
    set_special_bonds(0, 0, 0, 0, 0, 0);
}

std::span<const GhostField> PairLJDipoleCut::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_type, "PairLJDipoleCut"),
                                          GhostField::read_stable(kAtom_charge, "PairLJDipoleCut"),
                                          GhostField::read_each_step(kPointMoments[0], "PairLJDipoleCut"),
                                          GhostField::read_each_step(kPointMoments[1], "PairLJDipoleCut"),
                                          GhostField::read_each_step(kPointMoments[2], "PairLJDipoleCut"),
                                          GhostField::reduce_to_owner(kPointTorques[0], "PairLJDipoleCut"),
                                          GhostField::reduce_to_owner(kPointTorques[1], "PairLJDipoleCut"),
                                          GhostField::reduce_to_owner(kPointTorques[2], "PairLJDipoleCut")};
    return fields;
}

void PairLJDipoleCut::require_configurable_() const
{
    if (!parts_.empty())
        throw std::logic_error("PairLJDipoleCut: configure before build or release the current driver first");
}

void PairLJDipoleCut::set_special_bonds(double lj12, double lj13, double lj14, double c12, double c13, double c14)
{
    require_configurable_();
    for (double scale : {lj12, lj13, lj14, c12, c13, c14})
    {
        if (!std::isfinite(scale))
            throw std::invalid_argument("PairLJDipoleCut requires finite special weights");
    }
    lj_.set_weights({lj12, lj13, lj14});
    electro_.set_weights({c12, c13, c14});
}

void PairLJDipoleCut::build(const BuildContext& ctx)
{
    require_configurable_();
    auto& f = ctx.frame;
    const int n = f.nlocal();
    auto& atoms = f.block("atoms");
    const auto require_finite = [&](auto key) {
        if (!f.has("atoms", key.key) || atoms.unset(key.key))
        {
            throw std::runtime_error("PairLJDipoleCut requires atoms." + std::string(key.key) +
                                     "; supply charge and mux, muy, muz for every site");
        }
        const auto values = std::as_const(f).span(key);
        if (values.cols() != 1 ||
            !std::all_of(values.data(), values.data() + n, [](auto v) { return std::isfinite(v); }))
            throw std::runtime_error("PairLJDipoleCut requires finite scalar atoms." + std::string(key.key));
    };
    require_finite(kAtom_charge);
    for (auto key : kPointMoments)
        require_finite(key);
    const int* types = std::as_const(f).span(kAtom_type);
    int count = 0;
    for (int i = 0; i < n; ++i)
    {
        if (types[i] < 0 || types[i] == std::numeric_limits<int>::max())
        {
            throw std::invalid_argument(
                "PairLJDipoleCut requires nonnegative type indices with a representable type count");
        }
        count = std::max(count, types[i] + 1);
    }
    table_.build(count, shift_);
    for (auto key : kPointTorques)
    {
        if (!f.has("atoms", key.key))
            atoms.insert(key.key, kTorqueColumn);
        if (f.span(key).cols() != 1)
            throw std::runtime_error("PairLJDipoleCut requires scalar torque components");
    }
    for (auto key : kPointEnergies)
    {
        if (!f.meta.contains(key.key))
            f.meta.insert(key, 0.);
    }
    source_ = nullptr;
    partition_.reserve(f.capacity());
    for (auto* scales : {&lj_, &electro_})
        scales->rebuild(f, f.has_bonded() ? n : 0);
    const int slots = ctx.runtime.md.chunk_forces ? device::max_team() : 1;
    torques_.reserve(slots, f.capacity());
    if (ctx.runtime.md.chunk_forces)
        ctx.runtime.md.chunk_forces->reserve(slots, f.capacity());
    // A built evaluator has at least one energy slot, including serial runs.
    parts_.resize(slots);
}

void PairLJDipoleCut::destroy(const DestroyContext& /*ctx*/)
{
    parts_.clear();
    torques_.clear();
    source_ = nullptr;
}

// For d = r_i - r_j, p = mu_i, m = mu_j and s = 1/r, expand
// (q_i + p.grad)(q_j - m.grad)s. The coefficients of p and m in
// -grad U also multiply p cross d and m cross d in -mu cross dU/dmu.
// This shares a single inverse distance across all terms per neighbour.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one fused half-list walk shares the projections across both derivatives
void PairLJDipoleCut::compute(const LaunchContext& ctx)
{
    const double rc2 = pair_cutoff() * pair_cutoff();
    const auto& list = md::PairLoop::covering_list(ctx, rc2, "PairLJDipoleCut");
    const auto rows = md::PairRows::of(list);
    if (source_ != &list || version_ != list.version)
    {
        partition_.rebuild(rows.inum, rows.ilist, rows.numneigh, rows.firstneigh, rows.neighbors);
        source_ = &list;
        version_ = list.version;
    }
    const auto& f = std::as_const(ctx.frame);
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);
    const StorageReal* q = f.span(kAtom_charge);
    const StorageReal* mx = f.span(kPointMoments[0]);
    const StorageReal* my = f.span(kPointMoments[1]);
    const StorageReal* mz = f.span(kPointMoments[2]);
    const int* types = f.span(kAtom_type);
    const TagInt* tags = f.span(kAtom_tag);
    const double k = ctx.runtime.units.coulomb_constant();
    const double el2 = cut_coul_ * cut_coul_;
    const bool force = ctx.forces_requested;
    const bool stress = ctx.stress_requested;
    md::ForcePass forces(ctx);
    const int team = partition_.team(std::min(forces.team(), static_cast<int>(parts_.size())));
    // Only owner rows need slots when the entire halo consists of local images.
    const int* owner = ctx.runtime.md.image_owner_rows == f.n_total() ? ctx.runtime.md.image_owner : nullptr;
    const int touch = owner ? f.nlocal() : partition_.n_touch();
    forces.open(team, team, touch);
    md::ForceRows direct{ctx.frame.span(kPointTorques[0]).data(), ctx.frame.span(kPointTorques[1]).data(),
                         ctx.frame.span(kPointTorques[2]).data()};
    if (team > 1 && force)
    {
        torques_.bind(ctx.frame, true, kPointTorques);
        torques_.open(team, touch);
    }
    bool singular = false;
    // NOLINTNEXTLINE(readability-function-cognitive-complexity): the fused pair loop shares radial powers and angular derivatives
    const auto walk = [&]<bool Scaled> {
#pragma omp parallel for num_threads(team) if (team > 1) schedule(static) reduction(|| : singular)
        // NOLINTNEXTLINE(openmp-exception-escape): chunk slots are reserved at build, singularities reported after the join
        for (int chunk = 0; chunk < team; ++chunk)
        {
            const auto [begin, end] = partition_.range(chunk, team);
            const auto tf = forces.rows(chunk);
            const auto tq = team > 1 && force ? torques_.slot(chunk) : direct;
            // Reduce each SIMD lane in list order, then combine lanes once per
            // row (forces, torques) or chunk (energies, stress). Roundoff
            // budget: 1e-12 scaled for threaded sums, 1e-8 against bulk data.
            using B = xsimd::batch<double>;
            using Indices = xsimd::batch<std::int64_t>;
            constexpr int width = B::size;
            const B zero(0.);
            const B one(1.);
            std::array<B, 4> energy{zero, zero, zero, zero};
            std::array<B, 6> stress_sum{zero, zero, zero, zero, zero, zero};
            for (int ii = begin; ii < end; ++ii)
            {
                const int i = rows.ilist[ii];
                const B xi(x[i]);
                const B yi(y[i]);
                const B zi(z[i]);
                const B qi(q[i]);
                const B px(mx[i]);
                const B py(my[i]);
                const B pz(mz[i]);
                const auto* coeff = &table_(types[i], 0);
                B fix = zero;
                B fiy = zero;
                B fiz = zero;
                B tix = zero;
                B tiy = zero;
                B tiz = zero;
                const int stop = rows.firstneigh[i] + rows.numneigh[i];
                for (int entry = rows.firstneigh[i]; entry < stop;)
                {
                    const int count = std::min(width, stop - entry);
                    const int* partners = rows.neighbors + entry;
                    entry += count;
                    // Pad with a valid index for gathers. Zero weights exclude
                    // padded lanes even from the coincident-site check.
                    int tail[width];
                    if (count < width)
                    {
                        std::copy_n(partners, count, tail);
                        std::fill(tail + count, tail + width, i);
                        partners = tail;
                    }
                    const auto ids = Indices::load_unaligned(partners);
                    const B dx = xi - B::gather(x, ids);
                    const B dy = yi - B::gather(y, ids);
                    const B dz = zi - B::gather(z, ids);
                    const B r2 = dx * dx + dy * dy + dz * dz;
                    if (xsimd::all(r2 >= B(rc2)))
                        continue;

                    alignas(B) double cut2[width];
                    alignas(B) double lj1[width];
                    alignas(B) double lj2[width];
                    alignas(B) double lj3[width];
                    alignas(B) double lj4[width];
                    alignas(B) double offset[width];
                    alignas(B) double weights[width];
                    alignas(B) double electric_weights[width];
                    for (int lane = 0; lane < width; ++lane)
                    {
                        const int j = partners[lane];
                        const auto& lj = coeff[types[j]];
                        cut2[lane] = lj.epsilon == 0 ? 0 : lj.cut_ljsq;
                        lj1[lane] = lj.lj1;
                        lj2[lane] = lj.lj2;
                        lj3[lane] = lj.lj3;
                        lj4[lane] = lj.lj4;
                        offset[lane] = lj.offset;
                        weights[lane] = lane < count ? 1. : 0.;
                        electric_weights[lane] = lane < count ? k : 0.;
                        if constexpr (Scaled)
                        {
                            weights[lane] *= lj_.scale(tags[i], tags[j]);
                            electric_weights[lane] *= electro_.scale(tags[i], tags[j]);
                        }
                    }
                    const B w = B::load_aligned(weights);
                    const B h = B::load_aligned(electric_weights);
                    const auto radial = (r2 < B::load_aligned(cut2)) & (w != zero);
                    const auto electric = (r2 < B(el2)) & (h != zero);
                    const auto active = (radial | electric) & (r2 > zero);
                    const B qj = B::gather(q, ids);
                    const B jx = B::gather(mx, ids);
                    const B jy = B::gather(my, ids);
                    const B jz = B::gather(mz, ids);
                    if (xsimd::any((r2 == zero) & (radial | electric)))
                    {
                        const auto has_i = (qi != zero) | (px != zero) | (py != zero) | (pz != zero);
                        const auto has_j = (qj != zero) | (jx != zero) | (jy != zero) | (jz != zero);
                        singular |= xsimd::any((r2 == zero) & (radial | (electric & has_i & has_j)));
                    }
                    const B u = one / xsimd::select(active, r2, one);
                    const B u3 = u * u * u;
                    const B lj_energy =
                        u3 * (B::load_aligned(lj3) * u3 - B::load_aligned(lj4)) - B::load_aligned(offset);
                    energy[0] += xsimd::select(radial, w * lj_energy, zero);
                    const B a = px * dx + py * dy + pz * dz;
                    const B b = jx * dx + jy * dy + jz * dz;
                    const B c = px * jx + py * jy + pz * jz;
                    const B s = xsimd::select(electric, h * xsimd::sqrt(u), zero);
                    const B s3 = s * u;
                    const B s5 = s3 * u;
                    const B qq = qi * qj * s;
                    const B qmu = (qi * b - qj * a) * s3;
                    const B ab = 3 * a * b * s5;
                    energy[1] += qq;
                    energy[2] += qmu;
                    energy[3] += c * s3 - ab;
                    if (!force && !stress)
                        continue;
                    const B lj_force = w * u * u3 * (B::load_aligned(lj1) * u3 - B::load_aligned(lj2));
                    const B fd = xsimd::select(radial, lj_force, zero) + u * (qq + 3 * (qmu + c * s3) - 5 * ab);
                    const B fp = qj * s3 + 3 * b * s5;
                    const B fm = -qi * s3 + 3 * a * s5;
                    const B fx = fp * px + fm * jx + fd * dx;
                    const B fy = fp * py + fm * jy + fd * dy;
                    const B fz = fp * pz + fm * jz + fd * dz;
                    if (stress)
                    {
                        stress_sum[0] += dx * fx;
                        stress_sum[1] += dy * fy;
                        stress_sum[2] += dz * fz;
                        stress_sum[3] += dx * fy;
                        stress_sum[4] += dx * fz;
                        stress_sum[5] += dy * fz;
                    }
                    if (force)
                    {
                        fix += fx;
                        fiy += fy;
                        fiz += fz;
                        const B cx = s3 * (py * jz - pz * jy);
                        const B cy = s3 * (pz * jx - px * jz);
                        const B cz = s3 * (px * jy - py * jx);
                        tix += fp * (py * dz - pz * dy) - cx;
                        tiy += fp * (pz * dx - px * dz) - cy;
                        tiz += fp * (px * dy - py * dx) - cz;
                        alignas(B) double tx[width];
                        alignas(B) double ty[width];
                        alignas(B) double tz[width];
                        alignas(B) double ux[width];
                        alignas(B) double uy[width];
                        alignas(B) double uz[width];
                        (fm * (jy * dz - jz * dy) + cx).store_aligned(tx);
                        (fm * (jz * dx - jx * dz) + cy).store_aligned(ty);
                        (fm * (jx * dy - jy * dx) + cz).store_aligned(tz);
                        fx.store_aligned(ux);
                        fy.store_aligned(uy);
                        fz.store_aligned(uz);
                        // Multiple images can scatter into the same owner.
                        for (auto bits = active.mask(); bits; bits &= bits - 1)
                        {
                            const int lane = std::countr_zero(bits);
                            const int j = partners[lane];
                            const int dest = owner ? owner[j] : j;
                            tq.fx[dest] += tx[lane];
                            tq.fy[dest] += ty[lane];
                            tq.fz[dest] += tz[lane];
                            tf.fx[dest] -= ux[lane];
                            tf.fy[dest] -= uy[lane];
                            tf.fz[dest] -= uz[lane];
                        }
                    }
                }
                if (force)
                {
                    tf.fx[i] += xsimd::reduce_add(fix);
                    tf.fy[i] += xsimd::reduce_add(fiy);
                    tf.fz[i] += xsimd::reduce_add(fiz);
                    tq.fx[i] += xsimd::reduce_add(tix);
                    tq.fy[i] += xsimd::reduce_add(tiy);
                    tq.fz[i] += xsimd::reduce_add(tiz);
                }
            }
            md::Voigt6 virial;
            if (stress)
            {
                for (std::size_t axis = 0; axis < stress_sum.size(); ++axis)
                    virial.v[axis] = xsimd::reduce_add(stress_sum[axis]);
            }
            auto& e = parts_[chunk];
            for (std::size_t term = 0; term < energy.size(); ++term)
                e[term] = xsimd::reduce_add(energy[term]);
            forces.store(chunk, std::accumulate(e.begin(), e.end(), 0.), virial);
        }
    };
    if (lj_.tag_count() || electro_.tag_count())
    {
        walk.template operator()<true>();
    }
    else
    {
        walk.template operator()<false>();
    }
    if (team > 1 && force)
        torques_.flush();
    if (singular)
        throw std::runtime_error("PairLJDipoleCut: singular interaction at coincident sites");
    md::PairTotals{forces.energy(), forces.virial()}.flush_to(ctx);
    for (std::size_t term = 0; term < kPointEnergies.size(); ++term)
    {
        auto& value = ctx.frame.meta.get(kPointEnergies[term]);
        for (int c = 0; c < team; ++c)
            value += parts_[c][term];
    }
}
} // namespace ATV::cpu
