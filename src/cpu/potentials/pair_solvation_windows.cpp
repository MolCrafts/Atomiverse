#include "atomiverse/cpu/potentials/pair_solvation_windows.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/group_mask.h"

namespace ATV::cpu
{
PairSolvationWindows::PairSolvationWindows(double epsilon, double sigma, double sigma_c, double cutoff,
                                           const std::vector<std::array<double, 2>>& targets,
                                           std::array<double, 2> alpha, std::array<double, 2> power)
    : Pair(cutoff), lj_(epsilon, sigma, cutoff, alpha[1], power[1]), coul_(cutoff, sigma_c, alpha[0], power[0]),
      alpha_c_(alpha[0]), results_(targets.size())
{
    if (targets.empty() || !std::isnormal(cutoff * cutoff) || !std::isfinite(lj_.eps4) || !std::isnormal(lj_.sigma6) ||
        !std::isfinite(lj_.shift) || !std::isnormal(lj_.alpha_sigma6) || !std::isnormal(coul_.alpha_sigma6) ||
        !std::isfinite(power[0]) || !std::isfinite(power[1]) || power[0] < 1 || power[1] < 1)
        throw std::invalid_argument("Supply solvation targets, finite coefficients and powers >= 1");
    laws_.reserve(targets.size());
    for (const auto& target : targets)
    {
        auto law = [&](int leg, double scale) {
            const double b = potentials::internal::checked_coupling("solvation", target[leg], power[leg]);
            const potentials::internal::BeutlerKernel kernel(b, scale, power[leg]);
            if (!std::isfinite(kernel.slope) || (b < 1 && kernel.offset == 0))
                throw std::invalid_argument("Unrepresentable solvation softening");
            return kernel;
        };
        laws_.push_back({law(0, coul_.alpha_sigma6), law(1, lj_.alpha_sigma6)});
    }
}

std::vector<std::array<double, 2>> PairSolvationWindows::targets() const
{
    std::vector<std::array<double, 2>> couplings;
    couplings.reserve(laws_.size());
    for (const auto& law : laws_)
        couplings.push_back({law[0].lambda, law[1].lambda});
    return couplings;
}

void PairSolvationWindows::set_source(std::size_t index)
{
    available_ = false;
    if (index >= laws_.size())
        throw std::out_of_range("Invalid solvation source index");
    source_ = index;
}

const std::vector<std::array<double, 6>>& PairSolvationWindows::results() const
{
    if (!available_)
        throw std::logic_error("Evaluate solvation windows before reading results");
    return results_;
}

std::span<const GhostField> PairSolvationWindows::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_charge, "PairSolvationWindows"),
                                          GhostField::read_stable(kAtomGroupMask, "PairSolvationWindows")};
    return fields;
}

void PairSolvationWindows::build(const BuildContext& ctx)
{
    available_ = false;
    loop_.build(ctx);
    // SS, WW, then triples (SW, dC/dc, dL/dl) separated from the next writer.
    stride_ = 2 + 3 * laws_.size() + 64 / sizeof(double);
    const auto team = static_cast<std::size_t>(device::max_team());
    scratch_.resize(stride_ * (team == 1 ? 1 : team * md::PairRowPartition::kChunksPerThread));
}

void PairSolvationWindows::compute(const LaunchContext& ctx)
{
    available_ = false;
    const auto& f = ctx.frame;
    if (ctx.runtime.mpi_size != 1 || f.has_bonded())
        throw std::invalid_argument("Solvation windows require one rank and no bonded topology");
    for (int d = 0; d < 3; ++d)
    {
        if (f.box.periodic()[d] && !(f.box.face_height(d) >= 2 * pair_cutoff()))
            throw std::invalid_argument("Periodic cell heights must cover twice the solvation cutoff");
    }
    if (!f.has("atoms", "group_mask") || !f.has("atoms", "charge"))
        throw std::invalid_argument("Supply atoms.group_mask and atoms.charge for solvation windows");
    const int* mask = f.span(kAtomGroupMask);
    const StorageReal* charge = f.span(kAtom_charge);
    double net = 0;
    double magnitude = 0;
    int solute = 0;
    for (int i = 0; i < f.nlocal(); ++i)
    {
        if (!std::isfinite(charge[i]) || (mask[i] != 1 && mask[i] != 2))
            throw std::invalid_argument("Supply finite atoms.charge and atoms.group_mask values 1 or 2");
        if (mask[i] == 1)
        {
            ++solute;
            net += charge[i];
            magnitude += std::abs(charge[i]);
        }
    }
    if (solute == 0 || solute == f.nlocal() || !std::isfinite(magnitude) || !(std::abs(net) <= 1e-10 * magnitude))
        throw std::invalid_argument("Supply a neutral solute and nonempty solvent via atoms.group_mask");
    if (ctx.runtime.md.chunk_forces && device::max_team() > 1 &&
        static_cast<std::size_t>(device::max_team()) * md::PairRowPartition::kChunksPerThread >
            scratch_.size() / stride_)
        throw std::logic_error("Rebuild solvation windows after increasing the thread count");

    struct Kernel
    {
        const PairSolvationWindows& pair;
        const int* mask;
        const StorageReal* charge;
        double factor;
        double* scratch;
        [[nodiscard]] double cutoff_sq() const { return pair.pair_cutoff() * pair.pair_cutoff(); }
        [[nodiscard]] int row(int i) const { return i; }
        [[nodiscard]] bool singular_at_zero(int i, int j) const
        {
            return mask[i] == mask[j] || std::ranges::any_of(pair.laws_, [](const auto& law) {
                       return law[0].offset == 0 || law[1].offset == 0;
                   });
        }
        md::PairTerm operator()(int i, const md::PairSite& p, const md::PairChunk& chunk) const
        {
            double* sums = scratch + pair.stride_ * chunk.slot;
            const auto& lj = pair.lj_;
            const double qq = factor * charge[i] * charge[p.j];
            if (mask[i] == mask[p.j])
            {
                const double inv2 = 1 / p.r2;
                // Divide once by r^6 so the rounded reciprocal is not cubed.
                const double t = lj.sigma6 / (p.r2 * p.r2 * p.r2);
                const double g = qq * std::sqrt(inv2);
                const double energy = g - qq * pair.coul_.inv_rc + lj.eps4 * t * (t - 1) - lj.shift;
                sums[mask[i] - 1] += energy;
                return {inv2 * (g + 6 * lj.eps4 * t * (2 * t - 1)), energy};
            }
            // Each leg holds one coupling fixed. Reuse its value AND partial,
            // including the nonzero slope of the zero-amplitude term.
            md::PairTerm source;
            potentials::internal::SoftContribution<double> c{};
            potentials::internal::SoftContribution<double> l{};
            for (std::size_t k = 0; k < pair.laws_.size(); ++k)
            {
                const auto& law = pair.laws_[k];
                if (k == 0 || law[0].lambda != pair.laws_[k - 1][0].lambda)
                    c = law[0].coulomb(p.r2, qq, pair.coul_.inv_rc);
                if (k == 0 || law[1].lambda != pair.laws_[k - 1][1].lambda)
                    l = law[1].lj(p.r2, lj.sigma6, lj.eps4, lj.shift);
                sums[2 + 3 * k] += c.energy + l.energy;
                sums[3 + 3 * k] += c.derivative;
                sums[4 + 3 * k] += l.derivative;
                if (k == pair.source_)
                    source = {c.fpair + l.fpair, c.energy + l.energy};
            }
            return source;
        }
    };
    std::ranges::fill(scratch_, 0.);
    const Kernel kernel{*this, mask, charge, ctx.runtime.units.coulomb_constant(), scratch_.data()};
    loop_.run(ctx, kernel, "solvation").flush_to(ctx);
    for (std::size_t k = 0; k < results_.size(); ++k)
    {
        auto& r = results_[k];
        r.fill(0);
        for (std::size_t base = 0; base < scratch_.size(); base += stride_)
        {
            r[0] += scratch_[base];
            r[1] += scratch_[base + 1];
            r[2] += scratch_[base + 2 + 3 * k];
            r[4] += scratch_[base + 3 + 3 * k];
            r[5] += scratch_[base + 4 + 3 * k];
        }
        r[3] = r[0] + r[1] + r[2];
        if (!std::ranges::all_of(r, [](double x) { return std::isfinite(x); }))
            throw std::runtime_error("Nonfinite solvation measurement");
    }
    available_ = true;
}
} // namespace ATV::cpu
