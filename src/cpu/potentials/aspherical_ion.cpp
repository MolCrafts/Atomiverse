#include "atomiverse/cpu/potentials/aspherical_ion.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/dynamics/atom_sort.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"

namespace ATV::cpu
{
namespace
{
template <std::size_t N>
using Shape = std::array<double, N>;

constexpr double inv_sqrt2 = 1 / std::numbers::sqrt2;
constexpr double inv_sqrt6 = inv_sqrt2 / std::numbers::sqrt3;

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
    static_assert(Order == 6 || Order == 8);
    const double r2 = r * r;
    const double r4 = r2 * r2;
    const double scale = coefficient / (r4 * (Order == 6 ? r2 : r4));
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
// its Hessian P'' w w^T. The positive self curvature makes each block SPD.
// Store only its lower triangle (column-major).
template <std::size_t N>
struct ShapeBlock
{
    double energy = 0;
    Shape<N> gradient{};
    std::array<double, N * N> hessian{};

    // Solve H step = gradient in this ion's storage. Symmetric elimination
    // factors H = L D L^T and applies the same updates to the single RHS.
    // The forward sweep leaves D^-1 L^-1 gradient in step and multipliers in
    // the lower triangle. This avoids a library dispatch per Newton step.
    bool solve(Shape<N>& step)
    {
        step = gradient;
        constexpr int n = N;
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

template <std::size_t N>
ShapeBlock<N> self_block(const Shape<N>& x, DipolarShape p, auto eta)
{
    const double plus = p.D * std::exp(p.beta * x[0]);
    const double minus = p.D * std::exp(-p.beta * x[0]);
    ShapeBlock<N> block{plus + minus};
    block.gradient[0] = p.beta * (plus - minus);
    block.hessian[0] = p.beta * p.beta * (plus + minus);
    const auto add_self = [&](std::size_t first, std::size_t end, double exponent) {
        const double lambda = exponent * exponent;
        const double energy =
            std::expm1(lambda * std::inner_product(x.begin() + first, x.begin() + end, x.begin() + first, 0.0));
        block.energy += energy;
        const double factor = 2 * lambda * (1 + energy);
        for (std::size_t d = first; d < end; ++d)
        {
            block.gradient[d] = factor * x[d];
            block.hessian[(N + 1) * d] = factor;
            for (std::size_t e = first; e <= d; ++e)
                block.hessian[N * e + d] += 2 * lambda * block.gradient[d] * x[e];
        }
    };
    add_self(1, 4, p.zeta);
    if constexpr (N == 9)
        add_self(4, N, eta);
    return block;
}

template <std::size_t N>
void add_gap(ShapeBlock<N>& block, const Shape<N>& x, double ux, double uy, double uz, double r,
             const IonLigand& ligand)
{
    Shape<N> w{1, ux, uy, uz};
    if constexpr (N == 9)
    {
        // 3 u^T E_m u for an orthonormal basis of traceless symmetric tensors.
        // The off-diagonal pairs each contribute twice to the Frobenius product.
        w[4] = 3 * inv_sqrt2 * (ux * ux - uy * uy);
        w[5] = 3 * inv_sqrt6 * (2 * uz * uz - ux * ux - uy * uy);
        w[6] = 6 * inv_sqrt2 * ux * uy;
        w[7] = 6 * inv_sqrt2 * ux * uz;
        w[8] = 6 * inv_sqrt2 * uy * uz;
    }
    const auto rep = repulsion(r - std::inner_product(w.begin(), w.end(), x.begin(), 0.0), ligand);
    block.energy += rep.energy;
    for (std::size_t d = 0; d < N; ++d)
    {
        block.gradient[d] += rep.slope * w[d];
        for (std::size_t e = 0; e <= d; ++e)
            block.hessian[N * e + d] += rep.curvature * w[d] * w[e];
    }
}

template <std::size_t N>
std::array<double, 3> gap_force(const double* x, const double* tensor, const std::array<double, 3>& u, double r,
                                const IonLigand& ligand)
{
    // The shift contains 3 u^T κ u. Its angular derivative contains 6 κ u.
    std::array<double, 3> angular{x[1], x[2], x[3]};
    double shift = std::inner_product(u.begin(), u.end(), angular.begin(), 0.0);
    if constexpr (N == 9)
    {
        const std::array<double, 3> ku{tensor[0] * u[0] + tensor[3] * u[1] + tensor[4] * u[2],
                                       tensor[3] * u[0] + tensor[1] * u[1] + tensor[5] * u[2],
                                       tensor[4] * u[0] + tensor[5] * u[1] + tensor[2] * u[2]};
        shift += 3 * std::inner_product(u.begin(), u.end(), ku.begin(), 0.0);
        for (int d = 0; d < 3; ++d)
            angular[d] += 6 * ku[d];
    }
    const double projection = std::inner_product(u.begin(), u.end(), angular.begin(), 0.0);
    const double slope = repulsion(r - x[0] - shift, ligand).slope;
    std::array<double, 3> f{};
    for (int d = 0; d < 3; ++d)
        f[d] = slope * (u[d] - (angular[d] - projection * u[d]) / r);
    return f;
}

template <std::size_t N>
double residual(const ShapeBlock<N>& block)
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

template <std::size_t N, class EvaluateBlock>
double relax(Shape<N>& x, double tol, int max_iter, const EvaluateBlock& evaluate)
{
    constexpr double failed = std::numeric_limits<double>::infinity();
    ShapeBlock<N> current = evaluate(x);
    for (int iter = 0;; ++iter)
    {
        const double norm = residual(current);
        if (norm <= tol)
            return current.energy;
        if (iter == max_iter || !std::isfinite(norm))
            return failed;
        Shape<N> step{};
        if (!current.solve(step))
            return failed;
        const double descent = std::inner_product(step.begin(), step.end(), current.gradient.begin(), 0.0);
        const double noise = 16 * std::numeric_limits<double>::epsilon() * current.energy;
        for (double scale = 1;; scale *= 0.5)
        {
            if (scale < std::numeric_limits<double>::epsilon())
                return failed;
            Shape<N> trial{};
            for (std::size_t d = 0; d < trial.size(); ++d)
                trial[d] = x[d] - scale * step[d];
            const ShapeBlock<N> next = evaluate(trial);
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
                             std::map<int, IonLigand> ligands, double tol, int max_iter, std::optional<double> eta)
    : cutoff_(cutoff), ion_type_(ion_type), shape_(shape), radial_(radial), ligands_(std::move(ligands)), tol_(tol),
      max_iter_(max_iter), eta_(eta)
{
    for (double v : {cutoff, shape.D, shape.beta, shape.zeta, tol})
    {
        if (!std::isfinite(v) || v <= 0)
        {
            throw std::invalid_argument(
                "AsphericalIon: cutoff, self parameters and tolerance must be finite and positive");
        }
    }
    if (eta && (!std::isfinite(*eta) || *eta <= 0))
        throw std::invalid_argument("AsphericalIon: eta must be finite and positive");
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
    // Evaluate restores the Frame after the pass. Keep all shape arrays in
    // that same input order even when another evaluator requests a sort.
    if (auto* sort = ctx.runtime.md.atom_sort)
        sort->disable();
    const auto capacity = static_cast<std::size_t>(std::max(64, ctx.frame.capacity()));
    ligand_.resize(capacity);
    trial_.resize((eta_ ? 9 : 4) * capacity);
    radii_.reserve(capacity);
    vectors_.reserve(3 * capacity);
    tensors_.reserve(6 * capacity);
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
    if (eta_)
    {
        launch_shape_<9>(ctx, *eta_);
    }
    else
    {
        launch_shape_<4>(ctx, std::nullopt);
    }
}

template <std::size_t N>
void AsphericalIon::launch_shape_(const LaunchContext& ctx, auto eta)
{
    auto& frame = ctx.frame;
    const int n = frame.nlocal();
    const auto count = static_cast<std::size_t>(n);
    if (count > ligand_.size())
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
            pairs.for_each(i, [&](int, double, double, double, double r2) { overlap |= !(r2 > 0); });
            continue;
        }
        Shape<N> solution{};
        total += relax(solution, tol_, max_iter_, [&](const Shape<N>& x) {
            auto block = self_block(x, shape_, eta);
            pairs.for_each(i, [&](int j, double dx, double dy, double dz, double r2) {
                if (!(r2 > 0))
                {
                    overlap = true;
                    return;
                }
                if (r2 >= cutoff2 || !ligand_[j])
                    return;
                const double r = std::sqrt(r2);
                add_gap(block, x, -dx / r, -dy / r, -dz / r, length(r), *ligand_[j]);
            });
            return block;
        });
        std::copy(solution.begin(), solution.end(), trial_.data() + N * i);
    }
    if (overlap)
        throw std::runtime_error("AsphericalIon: overlapping ions or nonfinite separation");
    if (!std::isfinite(total))
        throw std::runtime_error("AsphericalIon: shape relaxation did not converge");

    // The solve already included P and the self energy. Add V once per edge.
    // Stationarity removes the response derivative, but rotation of u remains.
    radii_.resize(count);
    vectors_.resize(3 * count);
    tensors_.resize(6 * count);
    std::array<double, 6> virial{};
    const std::array<AccReal*, 3> forces = {frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)};
    for (int i = 0; i < n; ++i)
    {
        const auto row = static_cast<std::size_t>(i);
        auto* tensor = tensors_.data() + 6 * row;
        auto* vector = vectors_.data() + 3 * row;
        if (ligand_[i])
        {
            radii_[i] = 0;
            std::fill_n(vector, 3, 0.0);
            std::fill_n(tensor, 6, 0.0);
            continue;
        }
        const auto* x = trial_.data() + N * i;
        radii_[i] = x[0];
        std::copy_n(x + 1, 3, vector);
        if constexpr (N == 9)
        {
            tensor[0] = inv_sqrt2 * x[4] - inv_sqrt6 * x[5];
            tensor[1] = -inv_sqrt2 * x[4] - inv_sqrt6 * x[5];
            tensor[2] = 2 * inv_sqrt6 * x[5];
            tensor[3] = inv_sqrt2 * x[6];
            tensor[4] = inv_sqrt2 * x[7];
            tensor[5] = inv_sqrt2 * x[8];
        }
        else
        {
            std::fill_n(tensor, 6, 0.0);
        }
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
            std::array<double, 3> f{};
            if (p)
                f = gap_force<N>(x, tensor, u, r, *p);
            for (int d = 0; d < 3; ++d)
            {
                f[d] += radial.force * u[d];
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
}
} // namespace ATV::cpu
