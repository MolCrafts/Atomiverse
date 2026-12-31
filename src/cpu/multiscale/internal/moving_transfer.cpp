#include "atomiverse/cpu/multiscale/internal/moving_transfer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/cpu/multiscale/internal/moving_moments.h"
#include "atomiverse/cpu/multiscale/internal/prescribed_path.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{

// Signed heat and reactions of many atoms can almost cancel on a shared node.
class Sum
{
  public:
    void operator+=(long double x)
    {
        const auto next = sum_ + x;
        residual_ += std::abs(sum_) >= std::abs(x) ? (sum_ - next) + x : (x - next) + sum_;
        sum_ = next;
    }
    [[nodiscard]] long double value() const { return sum_ + residual_; }

  private:
    long double sum_ = 0, residual_ = 0;
};

using Triple = std::array<long double, 3>;
using VectorSum = std::array<Sum, 3>;

double narrow(long double x)
{
    if (!(std::abs(x) <= std::numeric_limits<double>::max()))
        throw std::invalid_argument("Nonfinite moving surface integral");
    return static_cast<double>(x);
}

void check(long double actual, long double expected)
{
    if (!(std::abs(actual - expected) < 1e-9L))
        throw std::invalid_argument("Unbalanced moving surface integral");
}

struct Node
{
    VectorSum impulse;
    Sum weight, heat;
};

struct Totals
{
    VectorSum surface, gap, correction, impulse, endpoint_moment;
    Sum nodal_work, slip_work, gap_work, work, heat, dual;
};

// Integral and first time moment of H_i times a linearly varying field.
struct Load
{
    long double mean, first;
    Load(const MovingMoments& m, std::size_t i, long double a, long double b)
        : mean((m.m0[i] - m.m1[i]) * a + m.m1[i] * b), first((m.m1[i] - m.m2[i]) * a + m.m2[i] * b)
    {
    }
};

struct Track
{
    // Use a nearby surface height and temperature to separate uniform fields
    // from small variations. The two constant contributions are analytic.
    long double height = 0, temperature = 0;
    VectorSum surface_moment;
    Sum begin_height, end_height, mean_height, first_height;
    Sum nodal_work, relative_work, gap, weight;
};

// In a frame translating with the chord, the cubic path has zero endpoints:
// p(s) - chord(s) = s(s-1)(bend + s twist). The slip velocity H'(s) X(s)
// is quadratic. Accumulate its coefficients independently of the path work.
struct Curve
{
    VectorSum bend, twist, constant, linear, quadratic;

    void add(const MovingMoments& m, std::size_t j, int d, long double x, long double dx)
    {
        const auto change = m.end[j] - m.begin[j];
        const auto c = m.quadratic[j];
        bend[d] += c * x + change * dx;
        twist[d] += c * dx;
        constant[d] += (change - c) * x;
        linear[d] += (change - c) * dx + 2 * c * x;
        quadratic[d] += 2 * c * dx;
    }
};

void distribute(const MovingMoments& m, std::size_t atom, std::span<const int> face, const MovingFrame& a,
                const MovingFrame& b, long double dt, std::span<Node> nodes, Track& track, Totals& totals, Curve* curve)
{
    const auto& origin = a.positions[atom];
    track.gap += m.gap;
    Sum constant;
    Sum linear;
    Sum quadratic;
    Sum cubic;
    for (std::size_t j = 0; j < face.size(); ++j)
    {
        const auto i = face[j];
        auto& node = nodes[i];
        track.weight += m.m0[j];
        node.weight += m.m0[j];
        const Load rate(m, j, a.heat_rates[atom], b.heat_rates[atom]);
        node.heat += dt * rate.mean;
        const long double change = static_cast<long double>(b.temperatures[i]) - a.temperatures[i];
        const long double temperature = a.temperatures[i] - track.temperature;
        if (m.polynomial)
        {
            const auto slope = m.end[j] - m.begin[j] - m.quadratic[j];
            constant += m.begin[j] * temperature;
            linear += m.begin[j] * change + slope * temperature;
            quadratic += slope * change + m.quadratic[j] * temperature;
            cubic += m.quadratic[j] * change;
        }
        else
        {
            totals.dual += dt * (rate.mean * temperature + rate.first * change);
        }

        Triple x{};
        Triple dx{};
        Triple force{};
        Triple first{};
        for (int d = 0; d < 3; ++d)
        {
            x[d] = static_cast<long double>(a.nodes[i][d]) - (d == 2 ? track.height : origin[d]);
            dx[d] = static_cast<long double>(b.nodes[i][d]) - a.nodes[i][d];
            const Load load(m, j, a.forces[atom][d], b.forces[atom][d]);
            node.impulse[d] += dt * load.mean;
            force[d] = load.mean;
            first[d] = load.first;
            track.nodal_work += dx[d] * load.mean;
            // Remove the atom translation before forming moments and slip.
            dx[d] -= static_cast<long double>(b.positions[atom][d]) - origin[d];
            track.relative_work += dx[d] * load.mean;
            if (curve)
                curve->add(m, j, d, x[d], dx[d]);
        }
        track.begin_height += m.begin[j] * x[2];
        track.end_height += m.end[j] * (x[2] + dx[2]);
        track.mean_height += m.m0[j] * x[2] + m.m1[j] * dx[2];
        track.first_height += m.m1[j] * x[2] + m.m2[j] * dx[2];
        // The angular impulse uses the moving nodal position, not its endpoint average.
        for (int d = 0; d < 3; ++d)
        {
            const int u = (d + 1) % 3;
            const int v = (d + 2) % 3;
            track.surface_moment[d] += x[u] * force[v] - x[v] * force[u] + dx[u] * first[v] - dx[v] * first[u];
        }
    }
    // Sum each coefficient of H(s)T(s) before applying a large reversing
    // heat rate. A constant interpolated temperature can have large gradients.
    if (m.polynomial)
    {
        const long double q = a.heat_rates[atom];
        const long double r = b.heat_rates[atom];
        totals.dual += dt * (constant.value() * (q + r) / 2 + linear.value() * (q + 2 * r) / 6 +
                             quadratic.value() * (q + 3 * r) / 12 + cubic.value() * (q + 4 * r) / 20);
    }
}

void transfer_segment(const MovingSegment& segment, std::span<const int> face, const MovingFrame& a,
                      const MovingFrame& b, long double dt, std::span<Node> nodes, Track& track, Totals& totals)
{
    const auto atom = segment.atom;
    const auto& origin = a.positions[atom];
    std::array<Vec3, 4> left;
    std::array<Vec3, 4> right;
    for (std::size_t j = 0; j < face.size(); ++j)
    {
        left[j] = a.nodes[face[j]];
        right[j] = b.nodes[face[j]];
    }
    const auto m = moving_moments({left.data(), face.size()}, {right.data(), face.size()}, origin, b.positions[atom],
                                  segment.s0, segment.s1);
    if (segment.s0 == 0)
    {
        const auto j = std::ranges::max_element(m.m0) - m.m0.begin();
        track.height = left[j].z();
        track.temperature = a.temperatures[face[j]];
    }
    distribute(m, atom, face, a, b, dt, nodes, track, totals, nullptr);
}

void finish_track(const Track& track, const MovingFrame& a, const MovingFrame& b, std::size_t atom, long double dt,
                  Totals& totals, const Curve* curve = nullptr)
{
    if (!(std::abs(track.weight.value() - 1) < 1e-12L))
        throw std::invalid_argument("Invalid moving surface row sum");
    const auto& origin = a.positions[atom];
    const auto& f = a.forces[atom];
    const auto& g = b.forces[atom];
    Triple dp{};
    Triple df{};
    Triple impulse{};
    Sum work;
    for (int d = 0; d < 3; ++d)
    {
        dp[d] = static_cast<long double>(b.positions[atom][d]) - origin[d];
        df[d] = static_cast<long double>(g[d]) - f[d];
        impulse[d] = dt * (static_cast<long double>(f[d]) + g[d]) / 2;
        totals.impulse[d] += impulse[d];
        work += (static_cast<long double>(f[d]) + g[d]) * dp[d] / 2;
    }
    const long double offset = static_cast<long double>(origin.z()) - track.height;
    const long double gap = -track.mean_height.value();
    const long double first_gap = -track.first_height.value();
    check(track.nodal_work.value() - track.relative_work.value(), work.value());
    totals.nodal_work += track.nodal_work.value();
    Triple mean{};
    Triple first{};
    if (curve)
    {
        Sum slip;
        Sum extra;
        for (int d = 0; d < 3; ++d)
        {
            const auto bend = curve->bend[d].value();
            const auto twist = curve->twist[d].value();
            mean[d] = -bend / 6 - twist / 12;
            first[d] = -bend / 12 - twist / 20;
            // Integrate f·p' by parts. The departure from the chord vanishes at both ends.
            extra += -df[d] * mean[d];
            const long double left = f[d];
            const long double right = g[d];
            slip += curve->constant[d].value() * (left + right) / 2;
            slip += curve->linear[d].value() * (left + 2 * right) / 6;
            slip += curve->quadratic[d].value() * (left + 3 * right) / 12;
        }
        check(track.relative_work.value() + slip.value(), extra.value());
        totals.slip_work += slip.value();
        work += extra.value();
    }
    else
    {
        // The vertically projected surface moves only in z in the atom's frame.
        // Integrate by parts about the initial height. Internal edge terms cancel.
        const long double initial = track.begin_height.value();
        const long double gap_work =
            df[2] * (track.mean_height.value() - initial) - g.z() * (track.end_height.value() - initial);
        check(track.gap.value(), offset + gap);
        totals.slip_work += -track.relative_work.value() - gap_work;
        totals.gap_work += gap_work;
        mean[2] = -gap;
        first[2] = -first_gap;
    }
    totals.work += work.value();
    const long double heat = dt * (static_cast<long double>(a.heat_rates[atom]) + b.heat_rates[atom]) / 2;
    totals.heat += heat;
    totals.dual += heat * track.temperature;

    for (int d = 0; d < 3; ++d)
    {
        const int u = (d + 1) % 3;
        const int v = (d + 2) % 3;
        const long double surface = dt * track.surface_moment[d].value();
        const auto relative = dt * (mean[u] * f[v] - mean[v] * f[u] + first[u] * df[v] - first[v] * df[u]);
        check(surface, relative);
        // The half kicks use chord endpoints. A curved surface track contributes
        // its own relative moment, while a vertical gap acts on the atom side.
        const long double correction = dt * (dp[u] * df[v] - dp[v] * df[u]) / 6;
        totals.correction[d] += correction - (curve ? relative : 0);
        if (!curve)
            totals.gap[d] += -relative;
        totals.surface[d] += surface;
        // Restore the translating origin's angular impulse, integrating s f(s).
        totals.surface[d] += dt * (dp[u] * (f[v] + 2.L * g[v]) - dp[v] * (f[u] + 2.L * g[u])) / 6;
        totals.surface[d] += (u == 2 ? track.height : origin[u]) * impulse[v];
        totals.surface[d] += -(v == 2 ? track.height : origin[v]) * impulse[u];
        if (u == 2)
            totals.gap[d] += offset * impulse[v];
        if (v == 2)
            totals.gap[d] += -offset * impulse[u];
        for (const auto* frame : {&a, &b})
        {
            const auto& p = frame->positions[atom];
            const auto& force = frame->forces[atom];
            totals.endpoint_moment[d] += dt * p[u] * force[v] / 2;
            totals.endpoint_moment[d] += -dt * p[v] * force[u] / 2;
        }
    }
}

void finish_balance(std::span<const Node> nodes, std::size_t atoms, const Totals& totals, SlidingBalance& balance)
{
    const auto count = nodes.size();
    Sum heat;
    Sum weight;
    VectorSum impulse;
    balance.weights.resize(count);
    balance.heat.resize(count);
    balance.impulse.resize(count);
    for (std::size_t i = 0; i < count; ++i)
    {
        balance.weights[i] = narrow(nodes[i].weight.value() / atoms);
        balance.heat[i] = narrow(nodes[i].heat.value());
        weight += balance.weights[i];
        heat += balance.heat[i];
        for (int d = 0; d < 3; ++d)
        {
            balance.impulse[i][d] = narrow(nodes[i].impulse[d].value());
            impulse[d] += balance.impulse[i][d];
        }
    }
    check(weight.value(), 1);
    check(heat.value(), totals.heat.value());
    for (int d = 0; d < 3; ++d)
    {
        check(impulse[d].value(), totals.impulse[d].value());
        balance.surface_moment[d] = narrow(totals.surface[d].value());
        balance.gap_moment[d] = narrow(totals.gap[d].value());
        balance.kick_correction[d] = narrow(totals.correction[d].value());
        check(static_cast<long double>(balance.surface_moment[d]) + balance.gap_moment[d] + balance.kick_correction[d],
              totals.endpoint_moment[d].value());
    }
    balance.nodal_work = narrow(totals.nodal_work.value());
    balance.slip_work = narrow(totals.slip_work.value());
    balance.gap_work = narrow(totals.gap_work.value());
    balance.work = narrow(totals.work.value());
    balance.thermal_dual = narrow(totals.dual.value());
    Sum residual;
    for (double term : {balance.nodal_work, balance.slip_work, balance.gap_work, -balance.work})
        residual += term;
    check(residual.value(), 0);
}

} // namespace

MovingBalance moving_transfer(std::span<const std::vector<int>> faces, const MovingFrame& start, const MovingFrame& end,
                              double dt, std::span<const std::size_t> prior)
{
    if (!(dt > 0) || !std::isfinite(dt))
        throw std::invalid_argument("Moving transfer requires a positive finite duration");
    MovingBalance result;
    result.segments = moving_crossings(faces, start, end, prior);
    auto& balance = result.balance;
    const auto count = start.nodes.size();
    const auto atoms = start.positions.size();
    std::vector<Node> nodes(count);
    Totals totals;
    Track track;
    for (const auto& part : result.segments)
    {
        if (part.s0 != 0)
            ++balance.events;
        if (part.loaded)
            ++balance.loaded_events;
        transfer_segment(part, faces[part.owner], start, end, dt, nodes, track, totals);
        if (part.s1 == 1)
        {
            finish_track(track, start, end, part.atom, dt, totals);
            result.gaps.push_back(narrow(track.gap.value()));
            track = {};
        }
    }

    finish_balance(nodes, atoms, totals, balance);
    return result;
}

SlidingBalance prescribed_transfer(std::span<const std::vector<int>> faces, const MovingFrame& start,
                                   const MovingFrame& end, std::span<const std::size_t> owners, double dt,
                                   std::span<const std::size_t> prior)
{
    if (!(dt > 0) || !std::isfinite(dt))
        throw std::invalid_argument("Prescribed transfer requires a positive finite duration");
    const auto rows = prescribed_path(faces, start, end, owners, prior);
    std::vector<Node> nodes(start.nodes.size());
    Totals totals;
    for (std::size_t atom = 0; atom < rows.size(); ++atom)
    {
        const auto& face = faces[owners[atom]];
        const auto& m = rows[atom];
        Track track;
        Curve curve;
        track.height = start.positions[atom].z();
        const auto j = std::ranges::max_element(m.m0) - m.m0.begin();
        track.temperature = start.temperatures[face[j]];
        distribute(m, atom, face, start, end, dt, nodes, track, totals, &curve);
        finish_track(track, start, end, atom, dt, totals, &curve);
    }
    SlidingBalance balance;
    finish_balance(nodes, rows.size(), totals, balance);
    return balance;
}

} // namespace ATV::cpu::multiscale::internal
