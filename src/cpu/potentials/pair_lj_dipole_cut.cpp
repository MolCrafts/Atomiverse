/// @file cpu/potentials/pair_lj_dipole_cut.cpp
/// @brief Truncated monopole and dipole expansion of the Coulomb Green function.
#include "atomiverse/cpu/potentials/pair_lj_dipole_cut.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include <cmath>
#include <limits>
#include <numeric>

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
            md::Voigt6 virial;
            std::array<double, 4> e{};
            for (int ii = begin; ii < end; ++ii)
            {
                const int i = rows.ilist[ii];
                const double xi = x[i];
                const double yi = y[i];
                const double zi = z[i];
                const double qi = q[i];
                const double px = mx[i];
                const double py = my[i];
                const double pz = mz[i];
                const auto* coeff = &table_(types[i], 0);
                double fix = 0;
                double fiy = 0;
                double fiz = 0;
                double tix = 0;
                double tiy = 0;
                double tiz = 0;
                const int stop = rows.firstneigh[i] + rows.numneigh[i];
                for (int entry = rows.firstneigh[i]; entry < stop; ++entry)
                {
                    const int j = rows.neighbors[entry];
                    const double dx = xi - x[j];
                    const double dy = yi - y[j];
                    const double dz = zi - z[j];
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 >= rc2)
                        continue;
                    const int dest = owner ? owner[j] : j;
                    const auto& lj = coeff[types[j]];
                    double w = 1;
                    double h = k;
                    if constexpr (Scaled)
                    {
                        w = lj_.scale(tags[i], tags[j]);
                        h *= electro_.scale(tags[i], tags[j]);
                    }
                    const bool radial = r2 < lj.cut_ljsq && w != 0 && lj.epsilon != 0;
                    const bool electric = r2 < el2 && h != 0;
                    if (r2 == 0)
                    {
                        singular |= radial || (electric && (qi != 0 || px != 0 || py != 0 || pz != 0) &&
                                               (q[j] != 0 || mx[j] != 0 || my[j] != 0 || mz[j] != 0));
                        continue;
                    }
                    const double u = 1 / r2;
                    double fd = 0;
                    double fx = 0;
                    double fy = 0;
                    double fz = 0;
                    if (radial)
                    {
                        const double u3 = u * u * u;
                        e[0] += w * (u3 * (lj.lj3 * u3 - lj.lj4) - lj.offset);
                        fd = w * u * u3 * (lj.lj1 * u3 - lj.lj2);
                    }
                    if (electric)
                    {
                        const double qj = q[j];
                        const double jx = mx[j];
                        const double jy = my[j];
                        const double jz = mz[j];
                        const double a = px * dx + py * dy + pz * dz;
                        const double b = jx * dx + jy * dy + jz * dz;
                        const double c = px * jx + py * jy + pz * jz;
                        const double s = h * std::sqrt(u);
                        const double s3 = s * u;
                        const double s5 = s3 * u;
                        const double qq = qi * qj * s;
                        const double qmu = (qi * b - qj * a) * s3;
                        const double ab = 3 * a * b * s5;
                        e[1] += qq;
                        e[2] += qmu;
                        e[3] += c * s3 - ab;
                        if (force || stress)
                        {
                            fd += u * (qq + 3 * (qmu + c * s3) - 5 * ab);
                            const double fp = qj * s3 + 3 * b * s5;
                            const double fm = -qi * s3 + 3 * a * s5;
                            fx = fp * px + fm * jx;
                            fy = fp * py + fm * jy;
                            fz = fp * pz + fm * jz;
                            if (force)
                            {
                                const double cx = s3 * (py * jz - pz * jy);
                                const double cy = s3 * (pz * jx - px * jz);
                                const double cz = s3 * (px * jy - py * jx);
                                tix += fp * (py * dz - pz * dy) - cx;
                                tiy += fp * (pz * dx - px * dz) - cy;
                                tiz += fp * (px * dy - py * dx) - cz;
                                tq.fx[dest] += fm * (jy * dz - jz * dy) + cx;
                                tq.fy[dest] += fm * (jz * dx - jx * dz) + cy;
                                tq.fz[dest] += fm * (jx * dy - jy * dx) + cz;
                            }
                        }
                    }
                    fx += fd * dx;
                    fy += fd * dy;
                    fz += fd * dz;
                    if (stress)
                        virial.add_pair(dx, dy, dz, fx, fy, fz);
                    if (force)
                    {
                        fix += fx;
                        fiy += fy;
                        fiz += fz;
                        tf.fx[dest] -= fx;
                        tf.fy[dest] -= fy;
                        tf.fz[dest] -= fz;
                    }
                }
                if (force)
                {
                    tf.fx[i] += fix;
                    tf.fy[i] += fiy;
                    tf.fz[i] += fiz;
                    tq.fx[i] += tix;
                    tq.fy[i] += tiy;
                    tq.fz[i] += tiz;
                }
            }
            parts_[chunk] = e;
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
