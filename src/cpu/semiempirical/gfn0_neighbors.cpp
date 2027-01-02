/// @file src/cpu/semiempirical/gfn0_neighbors.cpp
/// @brief GFN0 molecular neighbor lists, finite-range interactions and coordination response.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/scf/dftd4.h"
#include "atomiverse/cpu/semiempirical/internal/gfn0_pairs.h"
#include "gfn0_basis.h"
#include "gfn0_workspace.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ATV::cpu::semiempirical
{
namespace
{

using basis_data::Gfn0Element;
using basis_data::kGfn0D4a1;
using basis_data::kGfn0D4a2;
using basis_data::kGfn0D4s8;
using basis_data::kGfn0RepEnScale;
using basis_data::kGfn0SrbPrefactor;
using basis_data::kGfn0SrbShift;
using internal::pauling_en;
using Grad3 = std::array<double, 3>;

using internal::Gfn0Pairs;
using internal::kGfn0Cutoff;

constexpr double kInteractionRadius = kGfn0Cutoff * units::kBohrInAngstrom;
// CellList tests a strict upper bound. Pad private candidates only.
constexpr double kCandidateRadius = kInteractionRadius * (1. + 16. * std::numeric_limits<StorageReal>::epsilon());

double bond_radius(const Gfn0Element& a, const Gfn0Element& b)
{
    return (a.rcov_d3_ang + b.rcov_d3_ang) * units::kAngstromInBohr * 4. / 3.;
}

void coordination_numbers(const std::vector<const Gfn0Element*>& el, const Gfn0Pairs& pairs, std::span<double> cn,
                          bool want_grad, std::span<double> cap)
{
    std::ranges::fill(cn, 0.);
    pairs.coordination([&](int i, int j, const Grad3&, double r2) {
        const internal::Gfn0Count count(std::sqrt(r2), bond_radius(*el[i], *el[j]));
        const double c = count.value();
        cn[i] += c;
        cn[j] += c;
    });
    constexpr double cnmax = 8.;
    const double logcut = std::log(1. + std::exp(cnmax));
    for (std::size_t i = 0; i < cn.size(); ++i)
    {
        if (want_grad)
            cap[i] = 1. / (1. + std::exp(cn[i] - cnmax));
        cn[i] = logcut - std::log(1. + std::exp(cnmax - cn[i]));
    }
}

double repulsion_energy(const std::vector<const Gfn0Element*>& el, const Gfn0Pairs& pairs, bool want_grad,
                        std::vector<Grad3>& g)
{
    double erep = 0;
    pairs.for_each(1.e-6, kGfn0Cutoff * kGfn0Cutoff, [&](int i, int j, const Grad3& rij, double r2) {
        const auto& ei = *el[i];
        const auto& ej = *el[j];
        const double r = std::sqrt(r2);
        const double den2 = (ei.en_ham - ej.en_ham) * (ei.en_ham - ej.en_ham);
        const double den4 = den2 * den2;
        const double alpha =
            std::sqrt(ei.rep_alpha * ej.rep_alpha) * (1.0 + (0.01 * den2 + 0.01 * den4) * kGfn0RepEnScale);
        const double repab = ei.zeff * ej.zeff;
        const double r2top34 = std::pow(r2, 0.75);
        const double expterm = std::exp(-alpha * r2top34) * repab;
        erep += expterm / r;
        if (want_grad)
        {
            const double r2top34top2 = r2top34 * r2top34;
            const double dtmp = expterm * (1.5 * alpha * r2top34 + 1.0) / r2top34top2;
            for (int k = 0; k < 3; ++k)
            {
                g[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] -= dtmp * rij[k];
                g[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] += dtmp * rij[k];
            }
        }
    });
    return erep;
}

double srb_energy(const std::vector<const Gfn0Element*>& el, const Gfn0Pairs& pairs, std::span<const double> cn,
                  bool want_grad, std::span<double> srb, std::vector<Grad3>& g)
{
    double esrb = 0;
    if (want_grad)
        std::ranges::fill(srb, 0.);
    pairs.for_each(0., 200., [&](int i, int j, const Grad3& rij, double r2) {
        const auto& ei = *el[i];
        const auto& ej = *el[j];
        const int zi = ei.z;
        const int zj = ej.z;
        if (!internal::srb_pair(zi, zj))
            return;
        const double ra = ei.srb_r0 + ei.srb_cnfak * cn[static_cast<std::size_t>(i)] + kGfn0SrbShift;
        const double rb = ej.srb_r0 + ej.srb_cnfak * cn[static_cast<std::size_t>(j)] + kGfn0SrbShift;
        const double ff = internal::srb_scale(ei.srb_en, ej.srb_en);
        const double rab0 = (ra + rb) * ff;
        const double rab = std::sqrt(r2);
        const double dr = rab - rab0;
        const double pre = internal::srb_steepness(pauling_en(zi), pauling_en(zj));
        const double expterm = kGfn0SrbPrefactor * std::exp(-pre * dr * dr);
        esrb += expterm;
        if (want_grad)
        {
            const double dtmp = 2.0 * pre * dr * expterm;
            const double invrab = 1.0 / rab;
            for (int k = 0; k < 3; ++k)
            {
                g[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] -= dtmp * rij[k] * invrab;
                g[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] += dtmp * rij[k] * invrab;
            }
            // dE/d rab0 = dtmp and rab0 = ff * (ra(CN_i) + rb(CN_j)).
            srb[i] += dtmp * ff * ei.srb_cnfak;
            srb[j] += dtmp * ff * ej.srb_cnfak;
        }
    });
    return esrb;
}

} // namespace

AccReal GFN0::neighbor_cutoff() const { return kInteractionRadius; }

std::optional<double> GFN0::native_neighbor_cutoff_(Frame& frame) const
{
    if (frame.nlocal() < 1)
        throw std::invalid_argument("GFN0: empty frame");
    const cpu::internal::OpenPositions open(frame);
    return std::max(kCandidateRadius, molecular_cutoff_(frame, "GFN0"));
}

void GFN0::build(const BuildContext& ctx)
{
    clear_results_();
    // The driver configures provider views after component build.
    if (!ctx.runtime.exec.runtime)
        internal::require_gfn0_list(ctx.runtime, cutoff_conversion(ctx.runtime.units)(neighbor_cutoff()));
    initialize_(ctx.frame);
}

void GFN0::prepare(const BuildContext& qm_ctx)
{
    clear_results_();
    initialize_(qm_ctx.frame);
    // Complete topology survives arbitrary motion. Only the owned coordinates
    // in compute_ enter distances, even for a model that expands after prepare.
    basis_->qm.emplace(true, qm_ctx.frame, nullptr, kCandidateRadius);
    basis_->qm->context()->runtime.units = units::UnitSystem::electronic();
}

void GFN0::evaluate(const LaunchContext& qm_ctx)
{
    clear_results_();
    auto& frame = qm_ctx.frame;
    if (!basis_ || !basis_->qm || frame.nlocal() != basis_->qm->context()->frame.nlocal())
        throw std::invalid_argument("GFN0: prepare the private QM model before evaluation");
    compute_(frame, *basis_->qm->context(), qm_ctx.forces_requested);
}

double GFN0::Basis::energy(GFN0& method, const LaunchContext& ctx, bool want_grad)
{
    // ScopedFrame converts owned coordinates. The provider retains its run units.
    const auto* parent = ctx.runtime.exec.inherited_units;
    const double reach = method.cutoff_conversion(parent ? *parent : ctx.runtime.units)(method.neighbor_cutoff());
    const Gfn0Pairs pairs(ctx, reach, xyz, seen);
    const auto n = xyz.size();
    const Rows rows(ctx, std::span(partners).first(n * (n - 1)), std::span(seen).first(n), "GFN0");
    const int n_at = static_cast<int>(numbers.size());
    const int chrg = method.charge();
    const auto filling = resolve_shells(chrg, method.multiplicity());

    if (want_grad)
        grad.assign(static_cast<std::size_t>(n_at), Grad3{});
    const auto counts = std::span(cn).first(n_at);
    coordination_numbers(elements, pairs, counts, want_grad, cap);
    const double e_ies = eeq_charges(method, rows, want_grad);
    const double e_rep = repulsion_energy(elements, pairs, want_grad, grad);
    const double e_srb = srb_energy(elements, pairs, counts, want_grad, std::span(srb).first(n_at), grad);

    const double cell[3] = {1.0, 1.0, 1.0};
    double e_d4 = 0;
    if (want_grad)
    {
        const auto d4 = cpu::scf::dftd4(
            numbers, xyz, cell, /*periodic=*/false, /*s6=*/1.0, kGfn0D4s8, kGfn0D4a1, kGfn0D4a2, /*ga=*/3.0,
            /*gc=*/2.0, /*wf=*/6.0, static_cast<double>(chrg), /*cn_cut=*/40.0, /*disp2_cut=*/60.0,
            /*s9=*/0.0);
        e_d4 = d4.energy;
        for (int a = 0; a < n_at; ++a)
        {
            grad[static_cast<std::size_t>(a)][0] -= d4.forces[static_cast<std::size_t>(a)][0];
            grad[static_cast<std::size_t>(a)][1] -= d4.forces[static_cast<std::size_t>(a)][1];
            grad[static_cast<std::size_t>(a)][2] -= d4.forces[static_cast<std::size_t>(a)][2];
        }
    }
    else
    {
        e_d4 =
            cpu::scf::dftd4_energy(numbers, xyz, cell, /*periodic=*/false, /*s6=*/1.0, kGfn0D4s8, kGfn0D4a1, kGfn0D4a2,
                                   /*ga=*/3.0, /*gc=*/2.0, /*wf=*/6.0, static_cast<double>(chrg), /*cn_cut=*/40.0,
                                   /*disp2_cut=*/60.0,
                                   /*s9=*/0.0);
    }

    const auto qat = method.last_charges();
    shift_levels(qat);
    const double e_h0 = eht_energy(method, rows, filling, want_grad);
    if (want_grad)
    {
        eeq_gradient(rows, qat, method.lambda_);
        // J dq = dx - dJ q. The band adjoint contributes lambda^T dx,
        // electrostatics -q^T dx. Contract the capped counts in reverse:
        // one weight per atom, then one scatter per bond, O(N + list size).
        auto& weights = method.cn_gradient_;
        for (int i = 0; i < n_at; ++i)
            weights[i] = cap[i] * (weights[i] + srb[i] + (method.lambda_[i] - qat[i]) * dxdcn[i]);
        pairs.coordination([&](int i, int j, const Grad3& d, double r2) {
            const double r = std::sqrt(r2);
            const internal::Gfn0Count count(r, bond_radius(*elements[i], *elements[j]));
            const double factor = (weights[i] + weights[j]) * count.slope() / r;
            for (int axis = 0; axis < 3; ++axis)
            {
                grad[i][axis] += factor * d[axis];
                grad[j][axis] -= factor * d[axis];
            }
        });
    }
    return e_h0 + e_rep + e_ies + e_d4 + e_srb;
}

} // namespace ATV::cpu::semiempirical
