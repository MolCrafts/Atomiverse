#include "atomiverse/cpu/potentials/pair_martini3.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>

namespace ATV::cpu
{
PairMartini3::PairMartini3(const std::vector<LJTypeCoeff>& coeffs, double cutoff, double coulomb, double ratio)
    : PairPotential(cutoff), table_(coeffs, cutoff), coulomb_(coulomb)
{
    if (!(coulomb > 0 && std::isfinite(coulomb) && ratio > 0))
        throw std::invalid_argument("Martini 3 needs positive dielectric and Coulomb parameters");
    const auto n = static_cast<std::size_t>(table_.named_types());
    std::set<std::pair<int, int>> seen;
    for (const auto& c : coeffs)
    {
        if (c.cutoff.value_or(cutoff) != cutoff || !seen.emplace(std::minmax(c.type_i, c.type_j)).second)
            throw std::invalid_argument("Martini 3 needs one common cutoff and distinct pairs");
    }
    if (seen.size() != n * (n + 1) / 2)
        throw std::invalid_argument("Martini 3 needs every pair including unlike beads");
    table_.build(0, true);
    // b = 1/(2D+1), including the conducting limit b = 0.
    const double b = 0.5 / (ratio + 0.5);
    krf_ = (0.5 - 1.5 * b) / (cutoff * cutoff * cutoff);
    crf_ = 1.5 * (1 - b) / cutoff;
}

void PairMartini3::build(const BuildContext& ctx)
{
    const auto& f = ctx.frame;
    const int* types = f.span(kAtom_type);
    const StorageReal* charges = f.span(kAtom_charge);
    for (int i = 0; i < f.nlocal(); ++i)
    {
        if (types[i] < 0 || types[i] >= table_.n_types() || !std::isfinite(charges[i]))
            throw std::invalid_argument("Supply a tabulated type and finite charge for every Martini 3 bead");
    }
    special_.build(f, 0, 1, 1);
    loop_.build(ctx);
}

namespace
{
// Both terms use the same minimum image, exclusions and cutoff, so their
// radial derivatives can share a single Newton scatter per neighbor.
struct MartiniKernel
{
    const LJTypeTable& table;
    const int* type;
    const StorageReal* charge;
    double coulomb, krf, crf;
    [[nodiscard]] double cutoff_sq() const { return table.cutoff() * table.cutoff(); }
    [[nodiscard]] int row(int i) const { return i; }
    [[nodiscard]] bool singular_at_zero(int /*i*/, int /*j*/) const { return true; }

    [[nodiscard]] md::PairTerm term(int i, int j, double /*weight*/, double r2) const
    {
        const auto& c = table(type[i], type[j]);
        const double inv2 = 1 / r2;
        const double inv6 = inv2 * inv2 * inv2;
        double energy = inv6 * (c.lj3 * inv6 - c.lj4) - c.offset;
        double force = inv2 * inv6 * (c.lj1 * inv6 - c.lj2);
        if (charge[i] != 0 && charge[j] != 0)
        {
            const double a = coulomb * charge[i] * charge[j];
            const double inv = std::sqrt(inv2);
            energy += a * (inv + krf * r2 - crf);
            force += a * (inv * inv2 - 2 * krf);
        }
        return {force, energy};
    }
    md::PairTerm operator()(int i, const md::PairSite& p, const md::PairChunk& /*chunk*/) const
    {
        return term(i, p.j, 1, p.r2);
    }
};
} // namespace

void PairMartini3::compute(const LaunchContext& ctx)
{
    const auto& f = ctx.frame;
    const MartiniKernel kernel{table_, f.span(kAtom_type), f.span(kAtom_charge), coulomb_, krf_, crf_};
    const auto& list = md::PairLoop::covering_list(ctx, kernel.cutoff_sq(), "Martini 3");
    const auto view = special_.rows(f, list);
    const auto totals = view.direct
                            ? loop_.run(ctx, view.rows, internal::SpecialPairRows::Direct{kernel, special_.topology(f)})
                            : loop_.run(ctx, view.rows, kernel);
    totals.flush_to(ctx);
}

void PairMartini3::destroy(const DestroyContext& /*ctx*/)
{
    special_ = {};
    loop_.reset();
}
} // namespace ATV::cpu
