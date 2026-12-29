#include "atomiverse/cpu/longrange/ewald_group_group.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/ewald_erfc.h"
#include "atomiverse/potentials/internal/damped_coulomb.h"
#include "internal/periodicity.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace ATV::cpu
{
EwaldGroupGroup::EwaldGroupGroup(double alpha, double cutoff, double accuracy, bool boundary, Screening screening)
    : sum_(alpha, accuracy), cutoff_(cutoff), boundary_(boundary), screening_(screening)
{
    if (!std::isfinite(alpha) || !std::isfinite(cutoff) || cutoff <= 0)
        throw std::invalid_argument("EwaldGroupGroup requires finite positive alpha and cutoff");
    if (screening != Screening::exact && screening != Screening::as26)
        throw std::invalid_argument("EwaldGroupGroup screening must be exact or as26");
}

std::span<const GhostField> EwaldGroupGroup::declare_ghosts() const
{
    static constexpr GhostField fields[]{GhostField::read_each_step(kAtom_x, "EwaldGroupGroup"),
                                         GhostField::read_each_step(kAtom_y, "EwaldGroupGroup"),
                                         GhostField::read_each_step(kAtom_z, "EwaldGroupGroup"),
                                         GhostField::read_stable(kAtom_charge, "EwaldGroupGroup"),
                                         GhostField::read_stable(kAtomGroupMask, "EwaldGroupGroup")};
    return fields;
}

std::vector<DefaultBinding> EwaldGroupGroup::default_bindings() const
{
    return {make_binding(evaluate::Phase::evaluate, 10)};
}

void EwaldGroupGroup::build(const BuildContext& ctx)
{
    const auto& frame = ctx.frame;
    if (ctx.runtime.mpi_size != 1)
        throw std::invalid_argument("EwaldGroupGroup requires one rank");
    longrange::internal::require_periodicity(frame.box);
    if (!frame.has("atoms", "group_mask") || !frame.has("atoms", "charge"))
        throw std::invalid_argument("Supply atoms.group_mask and atoms.charge for EwaldGroupGroup");
    const int* mask = frame.span(kAtomGroupMask);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const auto q = frame.span(kAtom_charge);
    std::array<int, 4> counts{};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if (mask[i] < 0)
            throw std::invalid_argument("Supply nonnegative atoms.group_mask for EwaldGroupGroup");
        if (!std::isfinite(x[i]) || !std::isfinite(y[i]) || !std::isfinite(z[i]) || !std::isfinite(q[i]))
            throw std::invalid_argument("EwaldGroupGroup requires finite coordinates and charges");
        ++counts[mask[i] & 3];
    }
    sum_.set_qqrd2e(ctx.runtime.units.coulomb_constant());
    sum_.rebuild(frame.box.inv_cell());
    sum_.resize_phases(std::max({counts[1], counts[2], counts[3]}), phases_);
    for (int g = 0; g < 3; ++g)
    {
        auto& group = groups_[g];
        const int n = counts[g + 1];
        group.x.resize(n);
        group.y.resize(n);
        group.z.resize(n);
        group.q.resize(n);
        group.re.resize(sum_.size());
        group.im.resize(sum_.size());
    }
    if (!pending_.contains(kEwaldGroupEnergy.key))
        pending_.insert(kEwaldGroupEnergy, 0.);
    if (!pending_.contains(kEwaldGroupForce.key))
        pending_.insert(kEwaldGroupForce, {});
}

void EwaldGroupGroup::launch(const LaunchContext& ctx)
{
    const auto& frame = ctx.frame;
    const int* mask = frame.span(kAtomGroupMask);
    const StorageReal* x = frame.span(kAtom_x);
    const StorageReal* y = frame.span(kAtom_y);
    const StorageReal* z = frame.span(kAtom_z);
    const StorageReal* q = frame.span(kAtom_charge);
    const double coulomb = ctx.runtime.units.coulomb_constant();
    double energy = 0;
    MetaF64x3 force{};
    const auto* list = ctx.runtime.md.pair_list;
    if (!list)
        throw std::runtime_error("EwaldGroupGroup requires a half NeighborList");

    // One visit per image contact. Both orientations contribute the same
    // energy, but opposite forces, when both endpoints are shared.
    const auto real = [&]<Screening mode> {
        using Batch = xsimd::batch<double>;
        constexpr int capacity = 256;
        static_assert(capacity % Batch::size == 0);
        double r2[capacity];
        double dx[capacity];
        double dy[capacity];
        double dz[capacity];
        double qq[capacity];
        double sign[capacity];
        double e[capacity];
        double f[capacity];
        int n = 0;
        const auto flush = [&] {
            std::fill(r2 + n, r2 + capacity, 1.);
            if constexpr (mode == Screening::exact)
            {
                md::ewald_pair_factors(r2, n, alpha(), e, f);
            }
            else
            {
                for (int i = 0; i < n; i += static_cast<int>(Batch::size))
                {
                    const Batch r = xsimd::sqrt(Batch::load_unaligned(r2 + i));
                    const Batch inv = 1. / r;
                    const Batch u = alpha() * r;
                    const Batch gaussian = xsimd::exp(-u * u);
                    const Batch h = potentials::internal::DampedCoulomb<true>::dsf_erfc(u, gaussian);
                    (h * inv).store_unaligned(e + i);
                    ((h + 1.12837917 * u * gaussian) * inv * inv * inv).store_unaligned(f + i);
                }
            }
            for (int i = 0; i < n; ++i)
            {
                energy += qq[i] * e[i];
                const double scalar = sign[i] * qq[i] * f[i];
                force[0] += scalar * dx[i];
                force[1] += scalar * dy[i];
                force[2] += scalar * dz[i];
            }
            n = 0;
        };
        list->for_each_pair([&](int i, int j) {
            const bool ab = (mask[i] & 1) && (mask[j] & 2);
            const bool ba = (mask[i] & 2) && (mask[j] & 1);
            if (!ab && !ba)
                return;
            const double rx = x[i] - x[j];
            const double ry = y[i] - y[j];
            const double rz = z[i] - z[j];
            const double dist2 = rx * rx + ry * ry + rz * rz;
            if (dist2 >= cutoff_ * cutoff_)
                return;
            if (dist2 == 0)
                throw std::invalid_argument("EwaldGroupGroup requires distinct selected positions");
            dx[n] = rx;
            dy[n] = ry;
            dz[n] = rz;
            r2[n] = dist2;
            qq[n] = coulomb * q[i] * q[j];
            sign[n] = ab - ba;
            if (++n == capacity)
                flush();
        });
        if (n)
            flush();
    };
    if (screening_ == Screening::exact)
    {
        real.template operator()<Screening::exact>();
    }
    else
    {
        real.template operator()<Screening::as26>();
    }

    // Transform A-only, B-only and I=A intersect B. Each selected ion
    // participates in just one O(N K) transform, sharing the phase workspace.
    std::array<int, 3> count{};
    std::array<double, 3> charge{};
    double shared_sq = 0;
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int g = (mask[i] & 3) - 1;
        if (g < 0)
            continue;
        auto& group = groups_[g];
        const int j = count[g]++;
        if (static_cast<std::size_t>(j) >= group.x.size())
            throw std::runtime_error("Keep atoms.group_mask fixed during an EwaldGroupGroup pass");
        group.x[j] = x[i];
        group.y[j] = y[i];
        group.z[j] = z[i];
        group.q[j] = q[i];
        charge[g] += q[i];
        if (g == 2)
            shared_sq += static_cast<double>(q[i]) * q[i];
    }
    for (int g = 0; g < 3; ++g)
    {
        auto& group = groups_[g];
        if (!count[g])
        {
            std::ranges::fill(group.re, 0.);
            std::ranges::fill(group.im, 0.);
            continue;
        }
        sum_.phases(group.x.data(), group.y.data(), group.z.data(), count[g], phases_);
        sum_.structure_factor(phases_, group.q.data(), count[g], group.re.data(), group.im.data());
    }

    // Half sphere: 2 Re(S_A conj(S_B)) counts I x I twice. Omit
    // Im(S_I conj(S_I)) algebraically for exactly zero identical-group force.
    const auto& [a, b, shared] = groups_;
    const double volume = frame.box.volume();
    const double prefactor = 4 * std::numbers::pi * coulomb / volume;
    for (std::size_t k = 0; k < sum_.size(); ++k)
    {
        const double ar = a.re[k] + shared.re[k];
        const double ai = a.im[k] + shared.im[k];
        const double br = b.re[k] + shared.re[k];
        const double bi = b.im[k] + shared.im[k];
        const double w = prefactor * sum_.kw()[k];
        energy += w * (2 * (ar * br + ai * bi) - shared.re[k] * shared.re[k] - shared.im[k] * shared.im[k]);
        const double cross = 2 * w * (a.im[k] * br - a.re[k] * bi + shared.im[k] * b.re[k] - shared.re[k] * b.im[k]);
        force[0] += cross * sum_.kx()[k];
        force[1] += cross * sum_.ky()[k];
        force[2] += cross * sum_.kz()[k];
    }
    energy += sum_.self_energy(shared_sq);
    if (boundary_)
    {
        const auto [qa, qb, qi] = charge;
        energy += sum_.net_charge_energy(1., volume) * (2 * (qa + qi) * (qb + qi) - qi * qi);
    }
    ctx.frame.meta.merge_missing(pending_);
    ctx.frame.meta.set(kEwaldGroupEnergy, energy);
    ctx.frame.meta.set(kEwaldGroupForce, force);
}
} // namespace ATV::cpu
