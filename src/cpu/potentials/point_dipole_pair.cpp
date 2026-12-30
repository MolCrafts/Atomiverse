/// @file cpu/potentials/point_dipole_pair.cpp
/// @brief Monopole and dipole expansion of the Coulomb Green function.
#include "atomiverse/cpu/potentials/internal/point_dipole_pair.h"
#include "atomiverse/cpu/potentials/internal/lj_sf_dipole_sf.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <xsimd/xsimd.hpp>

namespace ATV::cpu::internal
{
PointDipolePair::PointDipolePair(std::vector<LJTypeCoeff> coeffs, double cut_lj, std::optional<double> cut_coul)
    : PairPotential(cut_lj), table_(std::move(coeffs), cut_lj), cut_coul_(cut_coul.value_or(cut_lj))
{
    if (!(cut_coul_ > 0) || !std::isfinite(cut_coul_))
        throw std::invalid_argument("PointDipolePair requires a positive finite electrostatic cutoff");
    set_pair_cutoff_(default_reach());
    set_special_bonds(0, 0, 0, 0, 0, 0);
}

std::span<const GhostField> PointDipolePair::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_type, "PointDipolePair"),
                                          GhostField::read_stable(kAtom_charge, "PointDipolePair"),
                                          GhostField::read_each_step(kPointMoments[0], "PointDipolePair"),
                                          GhostField::read_each_step(kPointMoments[1], "PointDipolePair"),
                                          GhostField::read_each_step(kPointMoments[2], "PointDipolePair"),
                                          GhostField::reduce_to_owner(kPointTorques[0], "PointDipolePair"),
                                          GhostField::reduce_to_owner(kPointTorques[1], "PointDipolePair"),
                                          GhostField::reduce_to_owner(kPointTorques[2], "PointDipolePair")};
    return fields;
}

void PointDipolePair::require_configurable_() const
{
    if (!parts_.empty())
        throw std::logic_error("PointDipolePair: configure before build or release the current driver first");
}

void PointDipolePair::set_special_bonds(double lj12, double lj13, double lj14, double c12, double c13, double c14)
{
    require_configurable_();
    for (double scale : {lj12, lj13, lj14, c12, c13, c14})
    {
        if (!std::isfinite(scale))
            throw std::invalid_argument("PointDipolePair requires finite special weights");
    }
    lj_.set_weights({lj12, lj13, lj14});
    electro_.set_weights({c12, c13, c14});
}

void PointDipolePair::build(const BuildContext& ctx)
{
    require_configurable_();
    auto& f = ctx.frame;
    const int n = f.nlocal();
    auto& atoms = f.block("atoms");
    const auto require_finite = [&](auto key) {
        if (!f.has("atoms", key.key) || atoms.unset(key.key))
        {
            throw std::runtime_error("PointDipolePair requires atoms." + std::string(key.key) +
                                     "; supply charge and mux, muy, muz for every site");
        }
        const auto values = std::as_const(f).span(key);
        if (values.cols() != 1 ||
            !std::all_of(values.data(), values.data() + n, [](auto v) { return std::isfinite(v); }))
            throw std::runtime_error("PointDipolePair requires finite scalar atoms." + std::string(key.key));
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
                "PointDipolePair requires nonnegative type indices with a representable type count");
        }
        count = std::max(count, types[i] + 1);
    }
    resolve_coefficients(count, table_, tangents_);
    for (auto key : kPointTorques)
    {
        if (!f.has("atoms", key.key))
            atoms.insert(key.key, kTorqueColumn);
        if (f.span(key).cols() != 1)
            throw std::runtime_error("PointDipolePair requires scalar torque components");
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

void PointDipolePair::destroy(const DestroyContext& /*ctx*/)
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
void PointDipolePair::compute(const LaunchContext& ctx)
{
    const double rc2 = pair_cutoff() * pair_cutoff();
    const auto& list = md::PairLoop::covering_list(ctx, rc2, "PointDipolePair");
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
    const auto walk = [&]<bool Scaled, bool Shifted> {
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
                    // Pad with a valid index for gathers. The validity mask excludes
                    // padded lanes even from the coincident-site check.
                    int tail[width];
                    if (count < width)
                    {
                        std::copy_n(partners, count, tail);
                        std::fill(tail + count, tail + width, partners[0]);
                        partners = tail;
                    }
                    const auto ids = Indices::load_unaligned(partners);
                    const B dx = xi - B::gather(x, ids);
                    const B dy = yi - B::gather(y, ids);
                    const B dz = zi - B::gather(z, ids);
                    const B r2 = dx * dx + dy * dy + dz * dz;
                    if (xsimd::all(r2 >= B(rc2)))
                        continue;

                    // Partner types often repeat within a vector, even in mixtures.
                    // Broadcast a common row entry or gather each field in lane order.
                    int partner_types[width];
                    const int first = types[partners[0]];
                    bool uniform = true;
                    for (int lane = 0; lane < width; ++lane)
                    {
                        partner_types[lane] = types[partners[lane]];
                        uniform &= partner_types[lane] == first;
                    }
                    const auto field = [&](const auto* row, auto member) {
                        if (uniform)
                            return B(row[first].*member);
                        alignas(B) double values[width];
                        for (int lane = 0; lane < width; ++lane)
                            values[lane] = row[partner_types[lane]].*member;
                        return B::load_aligned(values);
                    };
                    const auto valid = B::batch_bool_type::from_mask((std::uint64_t{1} << count) - 1);
                    B w = one;
                    B h(k);
                    B edge = zero;
                    B coul2(el2);
                    B inverse_cut = zero;
                    if constexpr (Shifted)
                    {
                        const auto* shift = tangents_.data() + (coeff - table_.pairs().data());
                        edge = field(shift, &Tangent::edge_force);
                        coul2 = field(shift, &Tangent::coul_sq);
                        inverse_cut = field(shift, &Tangent::inv_coul);
                        h *= field(shift, &Tangent::scale);
                    }
                    if constexpr (Scaled)
                    {
                        alignas(B) double weights[width];
                        alignas(B) double electric_weights[width];
                        for (int lane = 0; lane < width; ++lane)
                        {
                            const int j = partners[lane];
                            weights[lane] = lj_.scale(tags[i], tags[j]);
                            electric_weights[lane] = electro_.scale(tags[i], tags[j]);
                        }
                        w = B::load_aligned(weights);
                        h *= B::load_aligned(electric_weights);
                    }
                    const B cut2 = field(coeff, &LJPairCoeff::cut_ljsq);
                    const auto radial =
                        valid & (r2 < cut2) & (field(coeff, &LJPairCoeff::epsilon) != zero) & (w != zero);
                    const auto electric = valid & (r2 < coul2) & (h != zero);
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
                    B lj_energy = u3 * (field(coeff, &LJPairCoeff::lj3) * u3 - field(coeff, &LJPairCoeff::lj4)) -
                                  field(coeff, &LJPairCoeff::offset);
                    if constexpr (Shifted)
                        lj_energy += 0.5 * edge * (r2 - cut2);
                    energy[0] += xsimd::select(radial, w * lj_energy, zero);
                    const B a = px * dx + py * dy + pz * dz;
                    const B b = jx * dx + jy * dy + jz * dz;
                    const B c = px * jx + py * jy + pz * jz;
                    const B inv = xsimd::sqrt(u);
                    const B s = xsimd::select(electric, h * inv, zero);
                    // t = 0 gives the unshifted law, with the shift factors
                    // folded to one at compile time for every cutoff pair.
                    const B t = Shifted ? xsimd::select(electric, r2 * inv * inverse_cut, zero) : zero;
                    const auto m = LJSFDipoleSFKernel::multipoles(t, u, s, qi, qj, a, b, c);
                    energy[1] += m.qq;
                    energy[2] += m.qmu;
                    energy[3] += m.mumu;
                    if (!force && !stress)
                        continue;
                    B lj_force = u * u3 * (field(coeff, &LJPairCoeff::lj1) * u3 - field(coeff, &LJPairCoeff::lj2));
                    if constexpr (Shifted)
                        lj_force -= edge;
                    const B fd = xsimd::select(radial, w * lj_force, zero) + m.radial;
                    const B fp = m.along_u;
                    const B fm = m.along_v;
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
                        const B cx = m.couple * (py * jz - pz * jy);
                        const B cy = m.couple * (pz * jx - px * jz);
                        const B cz = m.couple * (px * jy - py * jx);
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
        if (tangents_.empty())
        {
            walk.template operator()<true, false>();
        }
        else
        {
            walk.template operator()<true, true>();
        }
    }
    else
    {
        if (tangents_.empty())
        {
            walk.template operator()<false, false>();
        }
        else
        {
            walk.template operator()<false, true>();
        }
    }
    if (team > 1 && force)
        torques_.flush();
    if (singular)
        throw std::runtime_error("PointDipolePair: singular interaction at coincident sites");
    md::PairTotals{forces.energy(), forces.virial()}.flush_to(ctx);
    for (std::size_t term = 0; term < kPointEnergies.size(); ++term)
    {
        auto& value = ctx.frame.meta.get(kPointEnergies[term]);
        for (int c = 0; c < team; ++c)
            value += parts_[c][term];
    }
}
} // namespace ATV::cpu::internal
