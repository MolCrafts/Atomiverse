#include "atomiverse/cpu/potentials/dispersion_d3.h"

#include "atomiverse/core/dispersion/internal/d3_original.h"
#include "atomiverse/core/dispersion/internal/d3_zero.h"
#include "atomiverse/core/dispersion/internal/dftd3_reference.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ATV::cpu
{
namespace
{
using namespace dispersion::internal;
// Original D3 conversion factors in angstrom and eV.
constexpr double kBohr = 0.52917725;
constexpr double kC6Unit = 27.21140795 * kBohr * kBohr * kBohr * kBohr * kBohr * kBohr;
constexpr int kElements = std::size(kD3OriginalCovalent);
constexpr int kShared = 86; // The extended molecular table revised Fr and heavier elements.
constexpr int kSharedPairs = kShared * (kShared + 1) / 2;

int count(int a) { return a < kShared ? kD3ReferenceCount[a] : kD3OriginalCount[a - kShared]; }

int index(int a, int b)
{
    const int hi = std::max(a, b);
    return hi * (hi + 1) / 2 + std::min(a, b);
}

} // namespace

struct DispersionD3::Projection
{
    int center = -1;
    const Pair* pair = nullptr;
    double value[5]{}, derivative[5]{};
    const double* coefficients = nullptr;
    int step_i = 0, step_j = 0;
};

DispersionD3::DispersionD3(std::string damping, const std::string& functional_name, double cutoff, double cn_cutoff)
    : damping_(std::move(damping)), cutoff_(cutoff), cn_cutoff_(cn_cutoff)
{
    if (functional_name != functional() ||
        (damping_ != "bj" && damping_ != "bjm" && damping_ != "zero" && damping_ != "zerom"))
        throw std::invalid_argument("DispersionD3: use pbe with bj, bjm, zero or zerom damping");
    if (!(cn_cutoff > 0 && cn_cutoff <= cutoff && std::isfinite(cutoff)))
        throw std::invalid_argument("DispersionD3: require finite 0 < cn_cutoff <= cutoff");

    // Grimme et al., JCC 32, 1456 (2011) and Smith et al., JPCL 7, 2197 (2016).
    const double a1 = damping_ == "bjm" ? .012092 : .4289;
    const double a2 = damping_ == "bjm" ? 5.938951 : 4.4407;
    pairs_.resize(kElements * (kElements + 1) / 2);
    for (int a = 0; a < kElements; ++a)
    {
        for (int b = 0; b <= a; ++b)
        {
            const int p = index(a, b);
            const double q = 3 * kBohr * kBohr * kD3OriginalR2R4[a] * kD3OriginalR2R4[b];
            const double radius = a1 * std::sqrt(q) + kBohr * a2;
            const double r2 = radius * radius;
            const double r6 = r2 * r2 * r2;
            const double r0 = a < kShared ? kD3ReferenceR0[p] : kD3OriginalR0[p - kSharedPairs];
            pairs_[p] = {r0, q, r6, r6 * r2};
        }
    }
}

void DispersionD3::build(const BuildContext& ctx)
{
    if (ctx.runtime.units.name() != std::string_view("metal") || ctx.runtime.mpi_size != 1)
        throw std::invalid_argument("DispersionD3: use metal units on one rank");
    sites_.resize(ctx.frame.nlocal());
}

void DispersionD3::normalize_weights()
{
    // Grimme et al., JCP 132, 154104 (2010). Every original grid is
    // rectangular and positive. The Gaussian factors into two site weights.
    // For w_u = exp(-4(CN-u)^2)/Z, w'_u = 8 w_u (u - <u>).
    for (auto& site : sites_)
    {
        const int a = site.element;
        const double* ref = a < kShared ? kD3ReferenceCN[a] : kD3OriginalCN[a - kShared];
        double mean = 0;
        for (int u = 0; u < count(a); ++u)
        {
            const double delta = site.cn - ref[u];
            if (std::abs(delta) < std::abs(site.cn - ref[site.nearest]))
                site.nearest = u;
            site.weight[u] = std::exp(-4 * delta * delta);
            site.norm += site.weight[u];
            mean += site.weight[u] * ref[u];
        }
        if (site.norm == 0)
            continue;
        mean /= site.norm;
        for (int u = 0; u < count(a); ++u)
        {
            site.weight[u] /= site.norm;
            site.derivative[u] = 8 * site.weight[u] * (ref[u] - mean);
        }
    }
}

void DispersionD3::project(Projection& proj, int i, int partner) const
{
    const auto& a = sites_[i];
    // Contract w_i^T C and w'_i^T C once per centre and partner species.
    // The high-Z state is contiguous in both triangular tables.
    const int p = index(a.element, partner);
    proj.center = i;
    proj.pair = &pairs_[p];
    const bool shared = p < kSharedPairs;
    proj.coefficients = shared ? kD3ReferenceC6[p] : kD3OriginalC6[p - kSharedPairs];
    const int stride = shared ? 7 : count(std::max(a.element, partner));
    proj.step_i = a.element > partner ? 1 : stride;
    proj.step_j = a.element > partner ? stride : 1;
    for (int v = 0; v < count(partner); ++v)
    {
        double value = 0;
        double derivative = 0;
        for (int u = 0; u < count(a.element); ++u)
        {
            const double c = proj.coefficients[u * proj.step_i + v * proj.step_j];
            value += a.weight[u] * c;
            derivative += a.derivative[u] * c;
        }
        proj.value[v] = value * kC6Unit;
        proj.derivative[v] = derivative * kC6Unit;
    }
}

double DispersionD3::interpolate(const Projection& proj, Site& a, Site& b, double radial)
{
    // Below the raw normalization floor use the nearest record,
    // constant in both coordination numbers.
    if (a.norm * b.norm <= 1e-99)
        return kC6Unit * proj.coefficients[a.nearest * proj.step_i + b.nearest * proj.step_j];

    double c6 = 0;
    double di = 0;
    double dj = 0;
    // Unused weights and derivatives are zero. Keep the reference order
    // and fused rounding even when the compiler unrolls the fixed extent.
    for (std::size_t v = 0; v < b.weight.size(); ++v)
    {
        c6 = std::fma(proj.value[v], b.weight[v], c6);
        di = std::fma(proj.derivative[v], b.weight[v], di);
        dj = std::fma(proj.value[v], b.derivative[v], dj);
    }
    a.adjoint += radial * di;
    b.adjoint += radial * dj;
    return c6;
}

void DispersionD3::launch(const LaunchContext& ctx)
{
    auto& frame = ctx.frame;
    const auto& runtime = ctx.runtime.md;
    const auto* list = runtime.pair_list;
    if (!list || !(list->cutoff >= cutoff_))
        throw std::runtime_error("DispersionD3: register a half neighbor list covering the dispersion cutoff");
    if (list->cutoff + runtime.neighbor_skin <= cn_cutoff_)
        throw std::runtime_error("DispersionD3: use a wider neighbor list or positive skin to include the CN cutoff");
    const int owned = frame.nlocal();
    if (owned != static_cast<int>(sites_.size()))
        throw std::runtime_error("DispersionD3: rebuild after changing the atom count");
    if (frame.nghost() && (!runtime.image_owner || runtime.image_owner_rows != frame.n_total()))
        throw std::runtime_error("DispersionD3: require local periodic image owners");
    for (int row = owned; row < frame.n_total(); ++row)
    {
        if (runtime.image_owner[row] < 0 || runtime.image_owner[row] >= owned)
            throw std::runtime_error("DispersionD3: invalid periodic image owner");
    }
    if (!frame.has("atoms", kAtom_atomic_number.key))
        throw std::invalid_argument("DispersionD3: set atomic_number on every atom");
    const auto species = std::as_const(frame).span(kAtom_atomic_number);
    for (int i = 0; i < owned; ++i)
    {
        if (species[i] < 1 || species[i] > kElements)
            throw std::invalid_argument("DispersionD3: require atomic_number from 1 through 94");
        sites_[i] = {};
        sites_[i].element = species[i] - 1;
    }

    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    // Only positions come from the halo. Folding both ends onto owners
    // makes each image see the complete CN and the complete adjoint.
    auto visit = [&](double limit, auto within, auto&& action) {
        list->for_each_pair([&](int i, int row) {
            const double dx = x[i] - x[row];
            const double dy = y[i] - y[row];
            const double dz = z[i] - z[row];
            const double rr = dx * dx + dy * dy + dz * dz;
            if (within(rr, limit))
                action(i, row < owned ? row : runtime.image_owner[row], dx, dy, dz, rr);
        });
    };
    const double cn2 = cn_cutoff_ * cn_cutoff_;
    const double cut2 = cutoff_ * cutoff_;
    auto coordination = [](const Site& a, const Site& b, double rr) {
        const double ratio = kBohr * (kD3OriginalCovalent[a.element] + kD3OriginalCovalent[b.element]) / std::sqrt(rr);
        return std::pair{1 / (1 + std::exp(-16 * (ratio - 1))), ratio};
    };
    // The hard boundary contributes to the coordination number, but its
    // response is zero there. Direct dispersion also uses an open interval.
    visit(cn2, std::less_equal<>{}, [&](int i, int j, double, double, double, double rr) {
        if (rr == 0)
            throw std::invalid_argument("DispersionD3: require distinct positions");
        const double g = coordination(sites_[i], sites_[j], rr).first;
        sites_[i].cn += g;
        sites_[j].cn += g;
    });

    normalize_weights();

    md::ForcePass pass(ctx);
    pass.open(1);
    auto rows = pass.rows(0);
    md::Voigt6 virial;
    auto scatter = [&](int i, int j, double dx, double dy, double dz, double slope) {
        const double fx = slope * dx;
        const double fy = slope * dy;
        const double fz = slope * dz;
        if (ctx.forces_requested && i != j)
        {
            rows.fx[i] += fx;
            rows.fy[i] += fy;
            rows.fz[i] += fz;
            rows.fx[j] -= fx;
            rows.fy[j] -= fy;
            rows.fz[j] -= fz;
        }
        if (ctx.stress_requested)
            virial.add_pair(dx, dy, dz, fx, fy, fz);
    };

    const bool gradient = ctx.forces_requested || ctx.stress_requested;
    double energy = 0;
    std::array<Projection, kElements> cache{};
    auto evaluate = [&](auto radial) {
        visit(cut2, std::less<>{}, [&](int i, int j, double dx, double dy, double dz, double rr) {
            auto& a = sites_[i];
            auto& b = sites_[j];
            auto& proj = cache[b.element];
            if (proj.center != i)
                project(proj, i, b.element);
            const auto radial_pair = radial(*proj.pair, rr);
            const double c6 = interpolate(proj, a, b, radial_pair.value);
            energy -= radial_pair.value * c6;
            if (gradient)
                scatter(i, j, dx, dy, dz, radial_pair.slope * c6);
        });
    };
    using Radial = D3ZeroPair::Radial;
    if (damping_ == "zero")
    {
        evaluate([](const Pair& pair, double rr) {
            const double r2 = pair.radius * pair.radius;
            return D3ZeroPair{pair.q, 1.217 * 1.217 * r2, r2}.radial(rr, 1, .722);
        });
    }
    else if (damping_ == "zerom")
    {
        evaluate([](const Pair& pair, double rr) -> Radial {
            // Modified zero PBE has s8 = 0. Convert beta from inverse bohr to inverse angstrom.
            const double scaled = std::sqrt(rr) / (2.340218 * pair.radius);
            const double t = scaled + (.129434 / kBohr) * pair.radius;
            const double t2 = t * t;
            const double t6 = t2 * t2 * t2;
            const double power = t6 * t6 * t2;
            const double f = power / (power + 6);
            const double value = f / (rr * rr * rr);
            return {value, value * (14 * (1 - f) * scaled / t - 6) / rr};
        });
    }
    else
    {
        evaluate([s8 = damping_ == "bj" ? .7875 : .358940](const Pair& pair, double rr) -> Radial {
            const double r4 = rr * rr;
            const double r6 = r4 * rr;
            const double d6 = 1 / (r6 + pair.bj6);
            const double d8 = 1 / (r6 * rr + pair.bj8);
            const double term8 = s8 * pair.q * d8;
            return {d6 + term8, -6 * r4 * d6 * d6 - 8 * r6 * term8 * d8};
        });
    }

    if (gradient)
    {
        visit(cn2, std::less<>{}, [&](int i, int j, double dx, double dy, double dz, double rr) {
            const auto [g, ratio] = coordination(sites_[i], sites_[j], rr);
            const double slope = -16 * ratio * g * (1 - g) / rr;
            scatter(i, j, dx, dy, dz, (sites_[i].adjoint + sites_[j].adjoint) * slope);
        });
    }
    if (ctx.stress_requested)
        virial.flush_to(frame.meta.get(kStress));
    frame.meta.get(kEnergy) += energy;
    frame.meta.get(kEnergyPair) += energy;
}
} // namespace ATV::cpu
