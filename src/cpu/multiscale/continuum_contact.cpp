#include "atomiverse/cpu/multiscale/continuum_contact.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/finite_element/assembly.h"
#include "atomiverse/cpu/finite_element/weak_form.h"
#include "atomiverse/cpu/multiscale/continuum_tie.h"

namespace ATV::cpu
{
namespace
{

using Face = std::array<int, 3>;
constexpr double kInfinity = std::numeric_limits<double>::infinity();

struct Bounds
{
    Vec3 low{kInfinity, kInfinity, kInfinity};
    Vec3 high{-kInfinity, -kInfinity, -kInfinity};

    void include(const Bounds& other)
    {
        for (int d = 0; d < 3; ++d)
        {
            low[d] = std::min(low[d], other.low[d]);
            high[d] = std::max(high[d], other.high[d]);
        }
    }

    [[nodiscard]] double distance_squared(const Vec3& x) const
    {
        double result = 0;
        for (int d = 0; d < 3; ++d)
        {
            const double gap = std::max({low[d] - x[d], x[d] - high[d], 0.0});
            result += gap * gap;
        }
        return result;
    }
};

struct Projection
{
    Face nodes{};
    Vec3 weights, gap;
    double squared = kInfinity;

    void consider(const Face& face, const Vec3& w, const Vec3& delta)
    {
        const double r2 = delta.norm_squared();
        if (r2 < squared || (r2 == squared && face < nodes))
            *this = {face, w, delta, r2};
    }
};

struct Triangle
{
    Face nodes;
    Vec3 ab{}, ac{}, normal{};
    double aa{}, ab_ac{}, cc{}, inverse_det{};

    void refit(const std::vector<Vec3>& y, Bounds& surface)
    {
        for (int n : nodes)
            surface.include({y[n], y[n]});
        ab = y[nodes[1]] - y[nodes[0]];
        ac = y[nodes[2]] - y[nodes[0]];
        normal = ab.cross(ac);
        aa = ab.norm_squared();
        ab_ac = ab.dot(ac);
        cc = ac.norm_squared();
        inverse_det = 1 / normal.norm_squared();
    }

    void project(const std::vector<Vec3>& y, const Vec3& x, Projection& best) const
    {
        // Solve the Gram system for the plane projection. Outside the
        // simplex the minimizer lies on one of its three closed segments.
        const Vec3 ax = x - y[nodes[0]];
        const double b = ax.dot(ab);
        const double c = ax.dot(ac);
        const double s = (cc * b - ab_ac * c) * inverse_det;
        const double t = (aa * c - ab_ac * b) * inverse_det;
        if (s >= 0 && t >= 0 && s + t <= 1)
        {
            best.consider(nodes, {1 - s - t, s, t}, normal * (-normal.dot(ax) * inverse_det));
            return;
        }
        for (int i = 0; i < 3; ++i)
        {
            const int j = (i + 1) % 3;
            const Vec3 start = y[nodes[i]] - x;
            const Vec3 edge = y[nodes[j]] - y[nodes[i]];
            const double fraction = std::clamp(-start.dot(edge) / edge.norm_squared(), 0.0, 1.0);
            Vec3 w = Vec3::zeros();
            w[i] = 1 - fraction;
            w[j] = fraction;
            best.consider(nodes, w, start + edge * fraction);
        }
    }
};

struct Plane
{
    Face nodes{};
    Vec3 inward;
    int sign{};
};

struct Cell
{
    std::array<int, 4> nodes{};
    std::array<Plane, 4> planes;
    Vec3 center;
    std::size_t first{}, end{};
};

struct Branch
{
    Bounds volume, surface;
    int left = -1, right = -1, cell = -1;
};

} // namespace

// A median split on cell centers costs O(T log T) once for T tetrahedra.
// Refit both sets of bounds in O(T) as nodes move. Membership and closest
// point queries visit only intersecting or potentially nearer subtrees.
class ContinuumContact::Mesh
{
  public:
    explicit Mesh(const Frame& frame) : position_(frame.block("nodes").rows()), cells_(frame.block("elements").rows())
    {
        if (cells_.empty())
            throw std::invalid_argument("ContinuumContact needs a nonempty tetrahedral mesh");
        const fem::LinearTetrahedron element;
        std::map<Face, int> incidence;
        fem::for_each_element(frame, element, [&](int e, std::span<const int> row, std::span<const Vec3> x) {
            const double volume = (x[1] - x[0]).cross(x[2] - x[0]).dot(x[3] - x[0]);
            if (!(volume > 0) || !std::isfinite(volume))
                throw std::invalid_argument("ContinuumContact requires positive reference volumes");
            auto& cell = cells_[e];
            std::ranges::copy(row, cell.nodes.begin());
            for (int j = 0; j < 4; ++j)
                position_[row[j]] = x[j];
            cell.center = (x[0] + x[1] + x[2] + x[3]) * 0.25;
            for (int i = 0; i < 4; ++i)
            {
                // Face i is opposite vertex i. Sort its indices so both
                // incident cells use the same plane even at a seam.
                auto& plane = cell.planes[i];
                const auto& face = element.faces()[i];
                for (int j = 0; j < 3; ++j)
                    plane.nodes[j] = row[face[j].node];
                std::ranges::sort(plane.nodes);
                const auto [a, b, c] = plane.nodes;
                const Vec3 normal = (position_[b] - position_[a]).cross(position_[c] - position_[a]);
                plane.sign = normal.dot(x[i] - position_[a]) > 0 ? 1 : -1;
                auto [it, inserted] = incidence.try_emplace(plane.nodes, plane.sign);
                if (!inserted)
                {
                    if (it->second != -plane.sign)
                        throw std::invalid_argument("ContinuumContact needs manifold faces with opposite incidence");
                    it->second = 0;
                }
            }
        });
        for (auto& cell : cells_)
        {
            cell.first = surface_.size();
            for (const auto& plane : cell.planes)
            {
                if (incidence.at(plane.nodes) != 0)
                    surface_.push_back(Triangle{.nodes = plane.nodes});
            }
            cell.end = surface_.size();
        }
        if (surface_.empty())
            throw std::invalid_argument("ContinuumContact needs an exterior surface");
        std::vector<int> order(cells_.size());
        std::iota(order.begin(), order.end(), 0);
        tree_.reserve(2 * cells_.size() - 1);
        split(order);
        refit(frame);
    }

    void refit(const Frame& frame)
    {
        for (int d = 0; d < 3; ++d)
        {
            const auto x = frame.span(fem::kNodePosition[d]);
            const auto u = frame.span(fem::Elasticity::kUnknowns[d].value);
            for (std::size_t n = 0; n < position_.size(); ++n)
            {
                position_[n][d] = x[n] + u[n];
                if (!std::isfinite(position_[n][d]))
                    throw std::invalid_argument("ContinuumContact needs finite displaced nodes");
            }
        }
        for (auto& branch : tree_ | std::views::reverse)
        {
            if (branch.cell < 0)
            {
                branch.volume = tree_[branch.left].volume;
                branch.volume.include(tree_[branch.right].volume);
                branch.surface = tree_[branch.left].surface;
                branch.surface.include(tree_[branch.right].surface);
                continue;
            }
            auto& cell = cells_[branch.cell];
            branch.volume = {};
            branch.surface = {};
            for (auto& plane : cell.planes)
            {
                const auto [a, b, c] = plane.nodes;
                const Vec3& origin = position_[a];
                plane.inward = (position_[b] - origin).cross(position_[c] - origin) * plane.sign;
            }
            for (int n : cell.nodes)
                branch.volume.include({position_[n], position_[n]});
            const auto& first = cell.planes[0];
            const double volume = first.inward.dot(position_[cell.nodes[0]] - position_[first.nodes[0]]);
            if (!(volume > 0) || !std::isfinite(volume))
                throw std::invalid_argument("ContinuumContact: inverted or collapsed tetrahedron");
            for (auto i = cell.first; i < cell.end; ++i)
                surface_[i].refit(position_, branch.surface);
        }
    }

    [[nodiscard]] bool contains(const Vec3& x, int index = 0) const
    {
        const auto& branch = tree_[index];
        if (branch.volume.distance_squared(x) > 0)
            return false;
        if (branch.cell < 0)
            return contains(x, branch.left) || contains(x, branch.right);
        return std::ranges::all_of(cells_[branch.cell].planes, [&](const Plane& plane) {
            return plane.inward.dot(x - position_[plane.nodes[0]]) >= 0;
        });
    }

    void nearest(const Vec3& x, Projection& best, int index = 0) const
    {
        const auto& branch = tree_[index];
        if (branch.cell >= 0)
        {
            const auto& cell = cells_[branch.cell];
            for (auto i = cell.first; i < cell.end; ++i)
                surface_[i].project(position_, x, best);
            return;
        }
        int a = branch.left;
        int b = branch.right;
        double da = tree_[a].surface.distance_squared(x);
        double db = tree_[b].surface.distance_squared(x);
        if (da > db)
        {
            std::swap(a, b);
            std::swap(da, db);
        }
        if (da <= best.squared)
            nearest(x, best, a);
        if (db <= best.squared)
            nearest(x, best, b);
    }

  private:
    int split(std::span<int> order)
    {
        const int index = static_cast<int>(tree_.size());
        auto& branch = tree_.emplace_back();
        if (order.size() == 1)
        {
            branch.cell = order.front();
            return index;
        }
        Bounds bounds;
        for (int i : order)
            bounds.include({cells_[i].center, cells_[i].center});
        const Vec3 size = bounds.high - bounds.low;
        int axis = size[0] > size[1] ? 0 : 1;
        if (size[2] > size[axis])
            axis = 2;
        const auto mid = order.size() / 2;
        std::ranges::nth_element(order, order.subspan(mid).begin(), {}, [&](int i) { return cells_[i].center[axis]; });
        branch.left = split(order.first(mid));
        branch.right = split(order.subspan(mid));
        return index;
    }

    std::vector<Vec3> position_;
    std::vector<Cell> cells_;
    std::vector<Triangle> surface_;
    std::vector<Branch> tree_;
};

ContinuumContact::ContinuumContact(double stiffness) : stiffness_(stiffness)
{
    if (!(stiffness > 0) || !std::isfinite(stiffness))
        throw std::invalid_argument("ContinuumContact needs a finite positive stiffness");
}
ContinuumContact::~ContinuumContact() = default;
ContinuumContact::ContinuumContact(ContinuumContact&&) noexcept = default;
ContinuumContact& ContinuumContact::operator=(ContinuumContact&&) noexcept = default;

std::vector<DefaultBinding> ContinuumContact::default_bindings() const
{
    return {ATV::make_binding(ATV::md::Phase::pre_force), ATV::make_binding(ATV::md::Phase::force, 10)};
}

void ContinuumContact::build(const BuildContext& ctx)
{
    if (multi_rank_dd(ctx.runtime) || ctx.runtime.md.respa)
        throw std::invalid_argument("ContinuumContact needs one rank and a single timestep without rRESPA");
    for (int d = 0; d < 3; ++d)
    {
        if (!ctx.frame.has("nodes", fem::Elasticity::kUnknowns[d].value.key))
            throw std::invalid_argument("ContinuumContact: supply ux, uy and uz on all nodes");
        (void)ctx.frame.span(kNodeTieForce[d]);
    }
    mesh_ = std::make_unique<Mesh>(ctx.frame);
}

void ContinuumContact::launch(const LaunchContext& ctx)
{
    Frame& frame = ctx.frame;
    if (ctx.at(ATV::md::Phase::pre_force))
    {
        // The previous loads survive through the initial half-kick.
        if (ctx.forces_requested)
        {
            for (const auto& key : kNodeTieForce)
                std::fill_n(frame.span(key).data(), frame.block("nodes").rows(), 0.0);
        }
        return;
    }
    if (!ctx.at(ATV::md::Phase::force))
        return;
    mesh_->refit(frame);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const std::array<AccReal*, 3> force{frame.span(kAtom_fx).data(), frame.span(kAtom_fy).data(),
                                        frame.span(kAtom_fz).data()};
    std::array<AccReal*, 3> load{};
    for (int d = 0; d < 3; ++d)
        load[d] = frame.span(kNodeTieForce[d]).data();
    std::array<double, 6> virial{};
    energy_ = 0;
    const int n = owned_count(ctx);
    for (int i = 0; i < n; ++i)
    {
        const Vec3 atom{x[i], y[i], z[i]};
        if (!mesh_->contains(atom))
            continue;
        Projection hit;
        mesh_->nearest(atom, hit);
        if (hit.squared == 0)
            continue;
        // At the nearest point, changes of the weights move q tangentially,
        // perpendicular to q-x. Only the weighted node motions do work.
        const Vec3 f = hit.gap * stiffness_;
        energy_ += 0.5 * stiffness_ * hit.squared;
        if (ctx.forces_requested)
        {
            for (int d = 0; d < 3; ++d)
            {
                force[d][i] += f[d];
                for (int a = 0; a < 3; ++a)
                    load[d][hit.nodes[a]] -= hit.weights[a] * f[d];
            }
        }
        if (ctx.stress_requested)
        {
            for (int d = 0; d < 3; ++d)
                virial[d] -= hit.gap[d] * f[d];
            virial[3] -= hit.gap[0] * f[1];
            virial[4] -= hit.gap[0] * f[2];
            virial[5] -= hit.gap[1] * f[2];
        }
    }
    frame.meta.get(kEnergy) += energy_;
    if (ctx.stress_requested)
    {
        for (int v = 0; v < 6; ++v)
            frame.meta.get(kStress)[v] += virial[v];
    }
}

} // namespace ATV::cpu
