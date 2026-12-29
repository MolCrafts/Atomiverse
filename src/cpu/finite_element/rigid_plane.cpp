#include "atomiverse/cpu/finite_element/rigid_plane.h"
#include "atomiverse/cpu/finite_element/static_problem.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <vector>

#include <xtensor/generators/xbuilder.hpp>

namespace ATV::cpu::fem
{

RigidPlane::RigidPlane(const Vec3& normal, double offset) : offset_(offset)
{
    const double scale = std::max({std::abs(normal.x()), std::abs(normal.y()), std::abs(normal.z())});
    if (!(scale > 0) || !std::isfinite(normal.x()) || !std::isfinite(normal.y()) || !std::isfinite(normal.z()) ||
        !std::isfinite(offset))
        throw std::invalid_argument("RigidPlane needs a finite nonzero normal and a finite offset");
    normal_ = (normal / scale).normalized();
}

namespace
{

using linalg::RealVector;
constexpr double roundoff = 64 * std::numeric_limits<double>::epsilon();

struct Term
{
    int index;
    double weight;
};

// Each row of the substitution T has at most two terms. A gap gradient has at most three.
using Row = std::array<Term, 3>;

struct Constraint
{
    int node;
    double constant;
    Row gradient{};
    double squared = 0;
    bool active = false;
    double fraction = 0;
    double force = 0;
};

double product(const Row& row, const RealVector& values)
{
    double result = 0;
    for (const auto& [index, weight] : row)
    {
        if (weight != 0)
            result += weight * values(index);
    }
    return result;
}

// u = b + T y. Eliminate the largest free coefficient of each active row.
// Disjoint node supports keep T full rank and the transformed stiffness positive definite.
RealVector minimize(const SparseMatrix& k, const RealVector& f, const LinearSolver& solver,
                    std::span<const Constraint> contacts)
{
    const auto active = std::ranges::count(contacts, true, &Constraint::active);
    if (active == 0)
        return solver.solve(k, f);

    std::vector<Row> transform(f.size());
    RealVector b = xt::zeros<double>({f.size()});
    for (const auto& c : contacts)
    {
        if (c.active)
        {
            const auto [pivot, weight] = c.gradient.front();
            b(pivot) = -c.constant / weight;
            transform[pivot].front().index = -1;
        }
    }
    if (active == k.size())
        return b;

    int count = 0;
    for (auto& row : transform)
    {
        if (row.front().index != -1)
            row.front() = {count++, 1};
    }
    for (const auto& c : contacts)
    {
        if (!c.active)
            continue;
        const auto [pivot, weight] = c.gradient.front();
        for (int j = 1; j < 3; ++j)
        {
            const auto [index, coefficient] = c.gradient[j];
            if (coefficient != 0)
                transform[pivot][j - 1] = {transform[index].front().index, -coefficient / weight};
        }
    }

    // Tᵀ K T and Tᵀ (f − K b), visiting each stored entry at most twice.
    std::vector<std::map<int, double>> rows(count);
    RealVector rhs = xt::zeros<double>({static_cast<std::size_t>(count)});
    for (int i = 0; i < k.size(); ++i)
    {
        for (const auto& [r, a] : transform[i])
        {
            if (a == 0)
                continue;
            double load = f(i);
            k.for_row(i, [&](int j, double entry) {
                load -= entry * b(j);
                for (const auto& [s, d] : transform[j])
                {
                    if (d != 0)
                        rows[r][s] += a * entry * d;
                }
            });
            rhs(r) += a * load;
        }
    }
    const auto y = solver.solve(SparseMatrix(rows), rhs);
    for (int i = 0; i < k.size(); ++i)
        b(i) += product(transform[i], y);
    return b;
}

bool advance(std::span<Constraint> contacts, RealVector& u, const RealVector& target, double length)
{
    double first = 1;
    bool blocked = false;
    for (auto& c : contacts)
    {
        if (c.active)
            continue;
        c.fraction = std::numeric_limits<double>::infinity();
        const double end = c.constant + product(c.gradient, target);
        if (end < -roundoff * length)
        {
            const double start = std::max(0.0, c.constant + product(c.gradient, u));
            c.fraction = start / (start - end);
            first = std::min(first, c.fraction);
            blocked = true;
        }
    }
    if (blocked)
    {
        for (std::size_t i = 0; i < u.size(); ++i)
            u(i) = std::lerp(u(i), target(i), first);
        for (auto& c : contacts)
            c.active = c.active || c.fraction <= first + roundoff;
    }
    return blocked;
}

RealVector equilibrate(const SparseMatrix& k, const RealVector& f, const LinearSolver& solver,
                       std::span<Constraint> contacts, double length, double force)
{
    RealVector u = xt::zeros<double>({f.size()});
    if (f.size() == 0)
        return u;
    for (auto& c : contacts)
    {
        c.active = c.constant <= 0;
        if (c.active)
        {
            for (const auto& [index, weight] : c.gradient)
            {
                if (weight != 0)
                    u(index) = -c.constant * weight / c.squared;
            }
        }
    }
    // Contact must never supply a missing support. Check numerical pivots even
    // for zero loads or initially closed gaps. A first sparse open solve does this itself.
    if (!dynamic_cast<const SparseCholesky*>(&solver) || std::ranges::any_of(contacts, &Constraint::active))
        (void)SparseCholesky{}.solve(k, f);

    Constraint* released = nullptr;
    for (std::size_t step = 0; step < 8 * (contacts.size() + 1); ++step)
    {
        auto target = minimize(k, f, solver, contacts);
        if (target.size() != f.size() || !std::ranges::all_of(target, [](double v) { return std::isfinite(v); }))
            throw std::runtime_error("RigidPlane: invalid displacement from linear solver");
        if (advance(contacts, u, target, length))
        {
            if (released && released->active && released->fraction == 0)
                throw std::runtime_error("RigidPlane: contact set stagnated");
            released = nullptr;
            continue;
        }
        u = std::move(target);
        RealVector residual = k.multiply(u);
        residual -= f;
        released = nullptr;
        double minimum = -roundoff * force;
        for (auto& c : contacts)
        {
            c.force = c.active ? product(c.gradient, residual) / c.squared : 0;
            if (!std::isfinite(c.force))
                throw std::runtime_error("RigidPlane: nonfinite reaction");
            if (c.force < minimum)
            {
                minimum = c.force;
                released = &c;
            }
        }
        if (!released)
            return u;
        released->active = false;
    }
    throw std::runtime_error("RigidPlane: contact set did not converge");
}

struct Scale
{
    double length = 0;
    double force = 0;
    double unloaded = 0;
};

Scale scales(const Frame& frame, const SparseMatrix& whole, std::span<const int> equation,
             std::span<const Unknown> fields)
{
    Scale scale;
    const int nodes = frame.block("nodes").rows();
    for (const auto& key : kNodePosition)
    {
        const auto x = frame.span(key);
        double low = x[0];
        double high = x[0];
        for (int n = 0; n < nodes; ++n)
        {
            if (!std::isfinite(x[n]))
                throw std::invalid_argument("RigidPlane needs finite node positions");
            low = std::min(low, x[n]);
            high = std::max(high, x[n]);
        }
        scale.length = std::max(scale.length, high - low);
    }
    double stiffness = 0;
    double motion = 0;
    for (int i = 0; i < whole.size(); ++i)
    {
        whole.for_row(i, [&](int, double entry) {
            if (!std::isfinite(entry))
                throw std::invalid_argument("RigidPlane needs finite stiffness");
            stiffness = std::max(stiffness, std::abs(entry));
        });
    }
    for (std::size_t d = 0; d < fields.size(); ++d)
    {
        const auto load = frame.span(fields[d].load);
        const auto value = frame.span(fields[d].value);
        for (int n = 0; n < nodes; ++n)
        {
            if (!std::isfinite(load[n]) || !std::isfinite(value[n]))
                throw std::invalid_argument("RigidPlane needs finite loads and displacements");
            scale.force = std::max(scale.force, std::abs(load[n]));
            if (equation[n * fields.size() + d] < 0)
                motion = std::max(motion, std::abs(value[n]));
        }
    }
    scale.force = std::max(scale.force, stiffness * motion);
    scale.unloaded = stiffness * scale.length;
    if (!(scale.length > 0 && scale.unloaded > 0) || !std::isfinite(scale.unloaded) || !std::isfinite(scale.force))
        throw std::invalid_argument("RigidPlane needs positive finite mesh and force scales");
    return scale;
}

std::vector<Constraint> constraints(const Frame& frame, const RigidPlane& plane, std::span<const int> equation,
                                    std::span<const Unknown> fields, RealVector& full, std::vector<double>& gaps)
{
    constexpr auto how_to = "set nodes.contact_candidate to one int32 0 or 1 per node";
    const auto& nodes = frame.block(kContactCandidate.block);
    const auto& columns = nodes.columns();
    const auto column = columns.find(kContactCandidate.key);
    if (column == columns.end() || column->second.unset() || column->second.dtype() != kContactCandidate.dtype ||
        column->second.cols() != 1)
        throw std::invalid_argument(how_to);
    const auto mask = frame.span(kContactCandidate);
    const auto& normal = plane.normal();
    std::vector<Constraint> contacts;
    for (int n = 0; n < nodes.rows(); ++n)
    {
        if (mask[n] == 1)
        {
            contacts.push_back({n, 0});
        }
        else if (mask[n] != 0)
        {
            throw std::invalid_argument(how_to);
        }
    }
    for (int d = 0; d < 3; ++d)
    {
        const auto pos = frame.span(kNodePosition[d]);
        for (std::size_t n = 0; n < gaps.size(); ++n)
            gaps[n] += normal[d] * pos[n];
        if (static_cast<std::size_t>(d) >= fields.size())
            continue;
        const auto value = frame.span(fields[d].value);
        for (std::size_t n = 0; n < gaps.size(); ++n)
        {
            const auto i = n * fields.size() + d;
            if (equation[i] < 0)
            {
                full(i) = value[n];
                gaps[n] += normal[d] * value[n];
            }
        }
    }
    for (auto& c : contacts)
    {
        c.constant = gaps[c.node];
        for (int d = 0; d < static_cast<int>(fields.size()); ++d)
        {
            const int index = equation[c.node * fields.size() + d];
            if (index < 0)
                continue;
            c.gradient[d] = {index, normal[d]};
            c.squared += normal[d] * normal[d];
            if (std::abs(normal[d]) > std::abs(c.gradient.front().weight))
                std::swap(c.gradient.front(), c.gradient[d]);
        }
        if (c.squared == 0)
            throw std::invalid_argument("RigidPlane: leave a normal component free on each contact_candidate");
    }
    return contacts;
}

using Result = std::array<double, kContactResults.size()>;

double reactions(const Frame& frame, const Vec3& normal, std::span<const Unknown> fields, std::span<const int> equation,
                 const RealVector& internal, std::span<const Constraint> contacts, std::span<const double> gaps,
                 Scale scale, std::vector<Result>& results)
{
    double penetration = 0;
    double tension = 0;
    double complementarity = 0;
    for (const auto& c : contacts)
    {
        const double gap = gaps[c.node];
        scale.force = std::max(scale.force, std::abs(c.force));
        penetration = std::max(penetration, -gap);
        tension = std::max(tension, -c.force);
        complementarity = std::max(complementarity, std::abs(gap / scale.length * c.force));
        for (int d = 0; d < 3; ++d)
            results[c.node][1 + d] = normal[d] * std::max(0.0, c.force);
    }
    for (std::size_t n = 0; n < gaps.size(); ++n)
    {
        if (!std::isfinite(gaps[n]))
            throw std::runtime_error("RigidPlane: nonfinite gap");
        results[n][0] = gaps[n];
    }
    double error = std::max(tension, complementarity);
    for (std::size_t d = 0; d < fields.size(); ++d)
    {
        const auto load = frame.span(fields[d].load);
        double balance = 0;
        for (std::size_t n = 0; n < gaps.size(); ++n)
        {
            const auto i = n * fields.size() + d;
            const double external = load[n] + results[n][1 + d];
            const double residual = internal(i) - external;
            if (!std::isfinite(residual))
                throw std::runtime_error("RigidPlane: nonfinite force residual");
            if (equation[i] < 0)
            {
                results[n][4 + d] = residual;
                scale.force = std::max(scale.force, std::abs(residual));
            }
            else
            {
                error = std::max(error, std::abs(residual));
            }
            balance += external + results[n][4 + d];
        }
        if (!std::isfinite(balance))
            throw std::runtime_error("RigidPlane: nonfinite resultant");
        error = std::max(error, std::abs(balance));
    }
    return std::max(penetration / scale.length, error / (scale.force > 0 ? scale.force : scale.unloaded));
}

} // namespace

double StaticProblem::solve_contact_(Frame& frame, const std::vector<int>& equation, const System& system) const
{
    if (!contact_ || !system.whole)
        throw std::logic_error("StaticProblem: contact requires a plane and full stiffness");
    const auto& plane = *contact_;
    const auto& whole = *system.whole;
    const auto& normal = plane.normal();
    if (dynamic_cast<const AxialBar*>(weak_form_.get()))
    {
        if (!dynamic_cast<const LinearSegment*>(element_.get()) || normal.y() != 0 || normal.z() != 0)
            throw std::invalid_argument("RigidPlane: AxialBar needs LinearSegment and an x-normal plane");
        const auto edges = frame.span(kElementNodes);
        for (int d = 1; d < 3; ++d)
        {
            const auto pos = frame.span(kNodePosition[d]);
            for (int e = 0; e < frame.block("elements").rows(); ++e)
            {
                if (pos[edges(e, 0)] != pos[edges(e, 1)])
                    throw std::invalid_argument("RigidPlane: AxialBar segments must be parallel to x");
            }
        }
    }
    else if (!dynamic_cast<const Elasticity*>(weak_form_.get()) || element_->dimension() != 3)
    {
        throw std::invalid_argument("RigidPlane requires 3D Elasticity or AxialBar");
    }
    const auto fields = unknowns();
    const auto scale = scales(frame, whole, equation, fields);
    RealVector full = xt::zeros<double>({equation.size()});
    std::vector<double> gaps(equation.size() / fields.size(), -plane.offset());
    auto contacts = constraints(frame, plane, equation, fields, full, gaps);
    const auto u = equilibrate(system.k, system.f, *linear_solver_, contacts, scale.length, scale.force);
    for (std::size_t i = 0; i < equation.size(); ++i)
    {
        if (equation[i] >= 0)
        {
            full(i) = u(equation[i]);
            gaps[i / fields.size()] += normal[static_cast<int>(i % fields.size())] * full(i);
        }
    }
    std::vector<Result> results(gaps.size());
    const double error =
        reactions(frame, normal, fields, equation, whole.multiply(full), contacts, gaps, scale, results);
    if (!(error <= tol_))
        throw std::runtime_error("RigidPlane: equilibrium or contact residual exceeds tolerance");

    auto& nodes = frame.block("nodes");
    for (const auto& key : kContactResults)
    {
        if (!nodes.contains(key.key))
            nodes.insert(key.key, {.dtype = key.dtype});
        if (frame.span(key).cols() != 1)
            throw std::invalid_argument("RigidPlane needs scalar reaction and gap columns");
    }
    for (std::size_t j = 0; j < kContactResults.size(); ++j)
    {
        const auto output = frame.span(kContactResults[j]);
        for (std::size_t n = 0; n < results.size(); ++n)
            output[n] = results[n][j];
    }
    for (std::size_t d = 0; d < fields.size(); ++d)
    {
        const auto value = frame.span(fields[d].value);
        for (std::size_t n = 0; n < results.size(); ++n)
            value[n] = full(n * fields.size() + d);
    }
    return error;
}

} // namespace ATV::cpu::fem
