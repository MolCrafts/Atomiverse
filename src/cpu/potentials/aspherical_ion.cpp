#include "atomiverse/cpu/potentials/aspherical_ion.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/dynamics/atom_sort.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"

namespace ATV::cpu
{
namespace
{
using Shape = std::array<double, 4>;

void check_radial(const IonRadial& p)
{
    for (double v : {p.H, p.C6, p.C8})
    {
        if (!std::isfinite(v) || v < 0)
            throw std::invalid_argument("AsphericalIon: radial amplitudes must be finite and nonnegative");
    }
    for (double v : {p.h, p.m6, p.m8})
    {
        if (!std::isfinite(v) || v <= 0)
            throw std::invalid_argument("AsphericalIon: radial exponents must be finite and positive");
    }
}

struct Radial
{
    double energy, force;
};

// For small x, sum the omitted positive tail directly to avoid losing f_n to cancellation.
template <int Order>
Radial dispersion(double r, double coefficient, double exponent)
{
    if (coefficient == 0)
        return {};
    const double x = exponent * r;
    double term = std::exp(-x);
    double damping = 1 - term;
    for (int j = 1; j <= Order; ++j)
    {
        term *= x / j;
        damping -= term;
    }
    if (x < Order)
    {
        double tail = term * x / (Order + 1);
        damping = tail;
        for (int j = Order + 2; tail > damping * std::numeric_limits<double>::epsilon(); ++j)
        {
            tail *= x / j;
            damping += tail;
        }
    }
    const double scale = coefficient / std::pow(r, Order);
    return {-scale * damping, scale * (exponent * term - Order * damping / r)};
}

Radial radial_pair(double r, const IonRadial& p)
{
    const auto six = dispersion<6>(r, p.C6, p.m6);
    const auto eight = dispersion<8>(r, p.C8, p.m8);
    const double rep = p.H * std::exp(-p.h * r);
    return {rep + six.energy + eight.energy, p.h * rep + six.force + eight.force};
}

struct Repulsion
{
    double energy, slope, curvature;
};

Repulsion repulsion(double gap, const IonLigand& p)
{
    const double first = p.A * std::exp(-p.a * gap);
    const double second = p.B * std::exp(-p.k * gap);
    return {first + second, p.a * first + p.k * second, p.a * p.a * first + p.k * p.k * second};
}

// Each deformed gap touches only one variable site. Its gradient is S w and
// its Hessian P'' w w^T, w = (1,u). The positive self curvature makes each
// four-dimensional block SPD. Store only its lower triangle (column-major).
struct ShapeBlock
{
    double energy;
    Shape gradient{};
    std::array<double, 16> hessian{};

    // Solve H step = gradient in this ion's storage. Symmetric elimination
    // factors H = L D L^T and applies the same updates to the single RHS.
    // The forward sweep leaves D^-1 L^-1 gradient in step and multipliers in
    // the lower triangle. This avoids a library dispatch per Newton step.
    bool solve(Shape& step)
    {
        step = gradient;
        constexpr int n = std::tuple_size_v<Shape>;
        for (int k = 0; k < n; ++k)
        {
            const double pivot = hessian[n * k + k];
            if (!(pivot > 0) || !std::isfinite(pivot))
                return false;
            step[k] /= pivot;
            for (int j = k + 1; j < n; ++j)
            {
                double& entry = hessian[n * k + j];
                step[j] -= entry * step[k];
                const double multiplier = entry / pivot;
                for (int i = j; i < n; ++i)
                    hessian[n * j + i] -= hessian[n * k + i] * multiplier;
                entry = multiplier;
            }
        }
        for (int k = n - 1; k >= 0; --k)
        {
            for (int i = k + 1; i < n; ++i)
                step[k] -= hessian[n * k + i] * step[i];
        }
        return true;
    }
};

ShapeBlock self_block(const Shape& x, DipolarShape p)
{
    const double plus = p.D * std::exp(p.beta * x[0]);
    const double minus = p.D * std::exp(-p.beta * x[0]);
    const double z2 = p.zeta * p.zeta;
    const double shape = std::exp(z2 * std::inner_product(x.begin() + 1, x.end(), x.begin() + 1, 0.0));
    ShapeBlock block{plus + minus + (shape - 1)};
    block.gradient[0] = p.beta * (plus - minus);
    block.hessian[0] = p.beta * p.beta * (plus + minus);
    const double factor = 2 * z2 * shape;
    for (std::size_t d = 1; d < 4; ++d)
    {
        block.gradient[d] = factor * x[d];
        block.hessian[5 * d] = factor;
        for (std::size_t e = 1; e <= d; ++e)
            block.hessian[4 * e + d] += 2 * z2 * block.gradient[d] * x[e];
    }
    return block;
}

void add_gap(ShapeBlock& block, const Shape& x, const Shape& w, double r, const IonLigand& ligand)
{
    const auto rep = repulsion(r - std::inner_product(w.begin(), w.end(), x.begin(), 0.0), ligand);
    block.energy += rep.energy;
    for (std::size_t d = 0; d < 4; ++d)
    {
        block.gradient[d] += rep.slope * w[d];
        for (std::size_t e = 0; e <= d; ++e)
            block.hessian[4 * e + d] += rep.curvature * w[d] * w[e];
    }
}

double residual(const ShapeBlock& block)
{
    double norm = 0;
    for (double g : block.gradient)
    {
        if (!std::isfinite(g))
            return std::numeric_limits<double>::infinity();
        norm = std::max(norm, std::abs(g));
    }
    return norm;
}

template <class EvaluateBlock>
double relax(Shape& x, double tol, int max_iter, const EvaluateBlock& evaluate)
{
    constexpr double failed = std::numeric_limits<double>::infinity();
    x = {};
    ShapeBlock current = evaluate(x);
    for (int iter = 0;; ++iter)
    {
        const double norm = residual(current);
        if (norm <= tol)
            return current.energy;
        if (iter == max_iter || !std::isfinite(norm))
            return failed;
        Shape step{};
        if (!current.solve(step))
            return failed;
        const double descent = std::inner_product(step.begin(), step.end(), current.gradient.begin(), 0.0);
        const double noise = 16 * std::numeric_limits<double>::epsilon() * current.energy;
        for (double scale = 1;; scale *= 0.5)
        {
            if (scale < std::numeric_limits<double>::epsilon())
                return failed;
            Shape trial{};
            for (std::size_t d = 0; d < trial.size(); ++d)
                trial[d] = x[d] - scale * step[d];
            const ShapeBlock next = evaluate(trial);
            if (next.energy < current.energy - 1e-4 * scale * descent ||
                (next.energy <= current.energy + noise && residual(next) < norm))
            {
                x = trial;
                current = next;
                break;
            }
        }
    }
}
} // namespace

AsphericalIon::AsphericalIon(double cutoff, int ion_type, DipolarShape shape, IonRadial radial,
                             std::map<int, IonLigand> ligands, double tol, int max_iter)
    : cutoff_(cutoff), ion_type_(ion_type), shape_(shape), radial_(radial), ligands_(std::move(ligands)), tol_(tol),
      max_iter_(max_iter)
{
    for (double v : {cutoff, shape.D, shape.beta, shape.zeta, tol})
    {
        if (!std::isfinite(v) || v <= 0)
        {
            throw std::invalid_argument(
                "AsphericalIon: cutoff, self parameters and tolerance must be finite and positive");
        }
    }
    if (ion_type < 0 || max_iter < 1 || ligands_.empty())
    {
        throw std::invalid_argument(
            "AsphericalIon: provide an ion type, rigid ligand rows and a positive iteration cap");
    }
    check_radial(radial_);
    for (const auto& [type, p] : ligands_)
    {
        if (type < 0 || type == ion_type)
        {
            throw std::invalid_argument(
                "AsphericalIon: rigid types must be nonnegative and distinct from the ion type");
        }
        for (double v : {p.A, p.B, p.a, p.k})
        {
            if (!std::isfinite(v) || v <= 0)
                throw std::invalid_argument("AsphericalIon: gap parameters must be finite and positive");
        }
        check_radial(p.radial);
    }
}

std::span<const GhostField> AsphericalIon::declare_ghosts() const
{
    static constexpr std::array fields = {GhostField::read_stable(kAtom_type, "AsphericalIon")};
    return fields;
}

void AsphericalIon::build(const BuildContext& ctx)
{
    // Evaluate restores the Frame after the pass. Keep both shape arrays in
    // that same input order even when another evaluator requests a sort.
    if (auto* sort = ctx.runtime.md.atom_sort)
        sort->disable();
    const auto capacity = static_cast<std::size_t>(std::max(64, ctx.frame.capacity()));
    ligand_.resize(capacity);
    trial_.resize(capacity);
    radii_.reserve(capacity);
    vectors_.reserve(3 * capacity);
}

// Resolve coefficients again after a row permutation or a type change.
void AsphericalIon::assign_types_(const Frame& frame)
{
    const auto* type = frame.span(kAtom_type).data();
    const int n = frame.nlocal();
    for (int i = 0; i < n; ++i)
    {
        const auto it = ligands_.find(type[i]);
        if (it == ligands_.end() && type[i] != ion_type_)
            throw std::invalid_argument("AsphericalIon: supply a ligand row for every rigid type_id");
        ligand_[i] = it == ligands_.end() ? nullptr : &it->second;
    }
}

void AsphericalIon::launch(const LaunchContext& ctx)
{
    auto& frame = ctx.frame;
    const int n = frame.nlocal();
    const auto count = static_cast<std::size_t>(n);
    if (count > trial_.size())
        throw std::runtime_error("AsphericalIon: rebuild after growing the Frame beyond the shape workspace");
    const NearestPairs pairs(ctx, NeighborListMode::Full, cutoff_, "AsphericalIon");
    assign_types_(frame);
    constexpr auto au = units::PhysicalUnits::from_style(units::Style::electron);
    const auto& run = ctx.runtime.units.physical();
    const units::Conversion length(run.length(), au.length());
    const units::Conversion energy(au.energy(), run.energy());
    const units::Conversion force(au.force(), run.force());
    const double cutoff2 = cutoff_ * cutoff_;
    double total = 0;
    bool overlap = false;
#pragma omp parallel for schedule(static) reduction(+ : total) reduction(|| : overlap)
    for (int i = 0; i < n; ++i)
    {
        if (ligand_[i])
        {
            trial_[i] = {};
            pairs.for_each(i, [&](int, double, double, double, double r2) { overlap |= !(r2 > 0); });
            continue;
        }
        total += relax(trial_[i], tol_, max_iter_, [&](const Shape& x) {
            ShapeBlock block = self_block(x, shape_);
            pairs.for_each(i, [&](int j, double dx, double dy, double dz, double r2) {
                if (!(r2 > 0))
                {
                    overlap = true;
                    return;
                }
                if (r2 >= cutoff2 || !ligand_[j])
                    return;
                const double r = std::sqrt(r2);
                const Shape w = {1, -dx / r, -dy / r, -dz / r};
                add_gap(block, x, w, length(r), *ligand_[j]);
            });
            return block;
        });
    }
    if (overlap)
        throw std::runtime_error("AsphericalIon: overlapping ions or nonfinite separation");
    if (!std::isfinite(total))
        throw std::runtime_error("AsphericalIon: shape relaxation did not converge");

    // The solve already included P and the self energy. Add V once per edge.
    // Stationarity removes the response derivative, but rotation of u remains.
    std::array<double, 6> virial{};
    const std::array<AccReal*, 3> forces = {frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)};
    for (int i = 0; i < n; ++i)
    {
        if (ligand_[i])
            continue;
        const auto& x = trial_[i];
        pairs.for_each(i, [&](int j, double dx, double dy, double dz, double r2) {
            const auto* p = ligand_[j];
            if (r2 >= cutoff2 || (!p && i >= j))
                return;
            const double distance = std::sqrt(r2);
            const double r = length(distance);
            const std::array<double, 3> u = {-dx / distance, -dy / distance, -dz / distance};
            const auto radial = radial_pair(r, p ? p->radial : radial_);
            total += radial.energy;
            if (!ctx.forces_requested && !ctx.stress_requested)
                return;
            const double projection = std::inner_product(u.begin(), u.end(), x.begin() + 1, 0.0);
            const double slope = p ? repulsion(r - x[0] - projection, *p).slope : 0;
            std::array<double, 3> f{};
            for (int d = 0; d < 3; ++d)
            {
                f[d] = (radial.force + slope) * u[d] - slope * (x[d + 1] - projection * u[d]) / r;
                if (ctx.forces_requested)
                {
                    forces[d][i] -= force(f[d]);
                    forces[d][j] += force(f[d]);
                }
                virial[d] += r * u[d] * f[d];
            }
            virial[3] += r * u[0] * f[1];
            virial[4] += r * u[0] * f[2];
            virial[5] += r * u[1] * f[2];
        });
    }
    frame.meta.get(kEnergy) += energy(total);
    frame.meta.get(kEnergyPair) += energy(total);
    if (ctx.stress_requested)
    {
        for (int d = 0; d < 6; ++d)
            frame.meta.get(kStress)[d] += energy(virial[d]);
    }
    radii_.resize(count);
    vectors_.resize(3 * count);
    for (std::size_t i = 0; i < count; ++i)
    {
        radii_[i] = trial_[i][0];
        std::copy_n(trial_[i].begin() + 1, 3, vectors_.data() + 3 * i);
    }
}
} // namespace ATV::cpu
