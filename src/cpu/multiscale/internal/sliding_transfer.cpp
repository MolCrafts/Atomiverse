#include "atomiverse/cpu/multiscale/internal/sliding_transfer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::multiscale::internal
{
namespace
{

void check_axis(std::span<const double> axis)
{
    if (axis.size() < 2 || !std::isfinite(axis.front()))
        throw std::invalid_argument("Sliding transfer requires two or more finite nodes on each axis");
    for (std::size_t i = 1; i < axis.size(); ++i)
    {
        if (!(axis[i] > axis[i - 1]) || !std::isfinite(axis[i] - axis[i - 1]))
            throw std::invalid_argument("Sliding transfer requires positive finite grid spacings");
    }
}

std::size_t grid_size(std::span<const double> x_axis, std::span<const double> y_axis)
{
    check_axis(x_axis);
    check_axis(y_axis);
    if (x_axis.size() > std::numeric_limits<std::size_t>::max() / y_axis.size())
        throw std::invalid_argument("Sliding transfer requires a representable grid size");
    return x_axis.size() * y_axis.size();
}

void check_frame(const SlidingFrame& frame, std::size_t atoms, std::size_t nodes)
{
    if (atoms == 0 || frame.positions.size() != atoms || frame.forces.size() != atoms ||
        frame.heat_rates.size() != atoms || frame.heights.size() != nodes || frame.temperatures.size() != nodes)
        throw std::invalid_argument("Sliding transfer requires matching nonempty atom fields and full nodal fields");
    for (auto values : {frame.heat_rates, frame.heights, frame.temperatures})
    {
        for (double value : values)
        {
            if (!std::isfinite(value))
                throw std::invalid_argument("Sliding transfer requires finite heat rates, heights and temperatures");
        }
    }
    for (auto values : {frame.positions, frame.forces})
    {
        for (const auto& value : values)
        {
            for (int d = 0; d < 3; ++d)
            {
                if (!std::isfinite(value[d]))
                    throw std::invalid_argument("Sliding transfer requires finite positions and forces");
            }
        }
    }
}

// At a line crossing, interpolate a scalar p relative to a local origin r.
// The numerator is p0*(b-line) + p1*(line-a) - r*(b-a). Its exact zero
// distinguishes a true corner or vanishing load from two rounded coincidences.
// Keep the product and addition residuals in a nonoverlapping expansion.
long double crossing_numerator(double a, double b, double line, double p0, double p1, double r)
{
    const std::array<std::pair<long double, long double>, 6> terms{
        {{p0, b}, {-p0, line}, {p1, line}, {-p1, a}, {r, a}, {-r, b}}};
    std::array<long double, 12> parts{};
    std::size_t count = 0;
    for (auto [x, y] : terms)
    {
        const long double product = x * y;
        if (!std::isfinite(product) || (x != 0 && y != 0 && !std::isnormal(product)))
            throw std::invalid_argument("Sliding crossing exceeds the available exponent range");
        for (long double term : {std::fma(x, y, -product), product})
        {
            std::size_t kept = 0;
            for (std::size_t i = 0; i < count; ++i)
            {
                long double other = parts[i];
                if (std::abs(term) < std::abs(other))
                    std::swap(term, other);
                const long double sum = term + other;
                const long double residual = other - (sum - term);
                if (residual != 0)
                    parts[kept++] = residual;
                term = sum;
            }
            if (term != 0)
                parts[kept++] = term;
            count = kept;
        }
    }
    long double value = 0;
    for (std::size_t i = 0; i < count; ++i)
        value += parts[i];
    return value;
}

class AxisTrack
{
  public:
    AxisTrack(std::span<const double> axis, double a, double b) : axis_(axis), a_(a), b_(b)
    {
        if (std::min(a, b) < axis.front() || std::max(a, b) > axis.back() || !std::isfinite(b - a))
            throw std::invalid_argument("Sliding track is outside the grid or has a nonfinite displacement");
        // A stationary track on an interior line belongs to the positive side.
        const auto first = axis.begin() + 1;
        const auto last = axis.end() - 1;
        cell_ = (b >= a ? std::upper_bound(first, last, a) : std::lower_bound(first, last, a)) - first;
        local_ = local(a);
    }

    [[nodiscard]] std::size_t cell() const { return cell_; }
    [[nodiscard]] double start() const { return local_; }
    [[nodiscard]] bool crosses() const { return b_ > a_ ? line() < b_ : line() > b_; }
    [[nodiscard]] double time() const { return static_cast<double>((static_cast<long double>(line()) - a_) / delta()); }

    // Signed distance in the other coordinate at this crossing. Compare
    // before rounding either time, including for oppositely directed tracks.
    [[nodiscard]] long double offset(double p0, double p1, double origin) const
    {
        return crossing_numerator(a_, b_, line(), p0, p1, origin) / delta();
    }

    [[nodiscard]] long double progress_at(const AxisTrack& other) const
    {
        const long double distance = other.offset(a_, b_, line());
        return b_ > a_ ? distance : -distance;
    }

    double finish(bool crossing, const AxisTrack* cut) const
    {
        if (crossing)
            return b_ > a_ ? 1 : 0;
        if (!cut)
            return local(b_);
        const auto value = cut->offset(a_, b_, axis_[cell_]) / width();
        return std::clamp(static_cast<double>(value), 0.0, 1.0);
    }

    void advance(bool crossing, double end)
    {
        local_ = end;
        if (crossing)
        {
            cell_ = b_ > a_ ? cell_ + 1 : cell_ - 1;
            local_ = 1 - end;
        }
    }

  private:
    [[nodiscard]] double line() const { return axis_[cell_ + static_cast<std::size_t>(b_ > a_)]; }
    [[nodiscard]] long double delta() const { return static_cast<long double>(b_) - a_; }
    [[nodiscard]] long double width() const { return static_cast<long double>(axis_[cell_ + 1]) - axis_[cell_]; }
    [[nodiscard]] double local(double p) const
    {
        return static_cast<double>((static_cast<long double>(p) - axis_[cell_]) / width());
    }

    std::span<const double> axis_;
    double a_, b_, local_;
    std::size_t cell_;
};

// A dense cloud can contribute to the same node hundreds of thousands of
// times. Compensate both sides of the balance, including endpoint sums.
class Sum
{
  public:
    void operator+=(double increment)
    {
        const double next = total_ + increment;
        residual_ +=
            std::abs(total_) >= std::abs(increment) ? (total_ - next) + increment : (increment - next) + total_;
        total_ = next;
    }

    [[nodiscard]] double value() const { return total_ + residual_; }

  private:
    double total_ = 0, residual_ = 0;
};

class VectorSum
{
  public:
    void add(const Vec3& vector, double scale)
    {
        for (int d = 0; d < 3; ++d)
            components_[d] += vector[d] * scale;
    }

    // An offset can make the two products in a moment, or the moments
    // of two opposing loads, almost equal. Accumulate their low parts too.
    void add_cross(const Vec3& position, const Vec3& force)
    {
        for (int d = 0; d < 3; ++d)
        {
            const int j = (d + 1) % 3;
            const int k = (d + 2) % 3;
            const double a = position[j] * force[k];
            const double b = position[k] * force[j];
            components_[d] += a;
            components_[d] += std::fma(position[j], force[k], -a);
            components_[d] += -b;
            components_[d] += -std::fma(position[k], force[j], -b);
        }
    }

    [[nodiscard]] Vec3 value() const
    {
        return {components_[0].value(), components_[1].value(), components_[2].value()};
    }

  private:
    std::array<Sum, 3> components_;
};

struct NodeIntegral
{
    Sum weight, heat;
    VectorSum impulse;
};

struct Integrals
{
    VectorSum surface_moment, gap_moment;
    Sum nodal_work, slip_work, gap_work, thermal_dual;
};

struct Segment
{
    std::array<std::size_t, 4> nodes;
    double s0, s1, u0, u1, v0, v1;
};

std::size_t visit_segments(AxisTrack x, AxisTrack y, std::size_t nx, auto&& visit)
{
    std::size_t events = 0;
    double s0 = 0;
    for (;;)
    {
        bool cut_x = x.crosses();
        bool cut_y = y.crosses();
        if (cut_x && cut_y)
        {
            const long double progress = y.progress_at(x);
            cut_x = progress <= 0;
            cut_y = progress >= 0;
        }
        const AxisTrack* cut = cut_x ? &x : (cut_y ? &y : nullptr);
        const double s1 = cut ? cut->time() : 1;
        if (!(s0 < s1) || (cut && !(s1 < 1)))
            throw std::invalid_argument("Distinct sliding crossings or endpoints are unresolved in double precision");
        const double u1 = x.finish(cut_x, cut);
        const double v1 = y.finish(cut_y, cut);
        const auto n = x.cell() + nx * y.cell();
        visit(Segment{{n, n + 1, n + nx + 1, n + nx}, s0, s1, x.start(), u1, y.start(), v1}, cut);
        if (!cut)
            break;
        ++events;
        x.advance(cut_x, u1);
        y.advance(cut_y, v1);
        s0 = s1;
    }
    return events;
}

std::array<double, 4> shape(double u, double v) { return {(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v}; }

void integrate_segment(const Segment& part, std::size_t atom, const SlidingFrame& start, const SlidingFrame& end,
                       double dt, double origin, std::span<NodeIntegral> nodes, Integrals& result)
{
    // Three points integrate even the quartic products force × height and heat rate × temperature.
    static const double offset = std::sqrt(0.15);
    static const std::array<std::pair<double, double>, 3> rule{
        {{0.5 - offset, 5.0 / 18}, {0.5, 4.0 / 9}, {0.5 + offset, 5.0 / 18}}};
    const double ds = part.s1 - part.s0;
    const double du = part.u1 - part.u0;
    const double dv = part.v1 - part.v0;
    const Vec3 dx = end.positions[atom] - start.positions[atom];
    for (auto [t, w] : rule)
    {
        const double u = std::lerp(part.u0, part.u1, t);
        const double v = std::lerp(part.v0, part.v1, t);
        const double s = std::lerp(part.s0, part.s1, t);
        const auto h = shape(u, v);
        const Vec3 force = start.forces[atom] * (1 - s) + end.forces[atom] * s;
        const double rate = std::lerp(start.heat_rates[atom], end.heat_rates[atom], s);
        double height = 0;
        double rise = 0;
        double temperature = 0;
        for (std::size_t k = 0; k < h.size(); ++k)
        {
            const auto i = part.nodes[k];
            const double share = w * ds * h[k];
            nodes[i].weight += share;
            nodes[i].heat += dt * share * rate;
            nodes[i].impulse.add(force, dt * share);
            height += h[k] * std::lerp(start.heights[i] - origin, end.heights[i] - origin, s);
            rise += h[k] * (end.heights[i] - start.heights[i]);
            temperature += h[k] * std::lerp(start.temperatures[i], end.temperatures[i], s);
        }

        // Differentiate Q1 in the segment coordinate. No division by a narrow cell
        // or a rounded crossing interval enters the slip contribution.
        // Take each edge difference before interpolation. Both the global
        // height offset and the gap to the moving atom may dwarf this slope.
        const auto edge = [&](int from, int to) {
            const auto i = part.nodes[from];
            const auto j = part.nodes[to];
            return std::lerp(start.heights[j] - start.heights[i], end.heights[j] - end.heights[i], s);
        };
        const double slope = du * std::lerp(edge(0, 1), edge(3, 2), v) + dv * std::lerp(edge(0, 3), edge(1, 2), u);
        const Vec3 point = dx * s;
        const Vec3 surface{point.x(), point.y(), height};
        const double time_weight = dt * (w * ds);
        result.surface_moment.add(surface.cross(force), time_weight);
        result.gap_moment.add((point - surface).cross(force), time_weight);
        result.nodal_work += w * force.z() * (ds * rise);
        result.slip_work += w * force.dot({ds * dx.x(), ds * dx.y(), slope});
        result.gap_work += w * force.z() * (ds * (dx.z() - rise) - slope);
        result.thermal_dual += time_weight * rate * temperature;
    }
}

void check_balance(double integrated, double expected)
{
    if (!(std::abs(integrated - expected) < 1e-9))
        throw std::invalid_argument("Sliding transfer has a nonfinite or unbalanced integral");
}

} // namespace

SlidingWeights sliding_weights(std::span<const double> x_axis, std::span<const double> y_axis,
                               std::span<const std::span<const Vec3>> frames)
{
    const auto count = grid_size(x_axis, y_axis);
    if (frames.size() < 2 || frames.front().empty())
        throw std::invalid_argument("Sliding weights require at least two nonempty frames");
    const auto atoms = frames.front().size();
    for (auto frame : frames)
    {
        if (frame.size() != atoms)
            throw std::invalid_argument("Sliding weights require the same atom count in each frame");
        for (const auto& point : frame)
        {
            for (int d = 0; d < 3; ++d)
            {
                if (!std::isfinite(point[d]))
                    throw std::invalid_argument("Sliding weights require finite positions");
            }
        }
    }

    std::vector<Sum> weights(count);
    // Q1 is quadratic along each straight piece. Apply Simpson's rule in local coordinates.
    const auto integrate = [&](const Segment& part, const AxisTrack*) {
        const auto start = shape(part.u0, part.v0);
        const auto end = shape(part.u1, part.v1);
        const auto mid = shape((part.u0 + part.u1) / 2, (part.v0 + part.v1) / 2);
        for (std::size_t k = 0; k < part.nodes.size(); ++k)
            weights[part.nodes[k]] += (part.s1 - part.s0) * (start[k] + 4 * mid[k] + end[k]) / 6;
    };
    SlidingWeights result;
    for (std::size_t step = 1; step < frames.size(); ++step)
    {
        for (std::size_t i = 0; i < atoms; ++i)
        {
            const Vec3& a = frames[step - 1][i];
            const Vec3& b = frames[step][i];
            result.events += visit_segments({x_axis, a.x(), b.x()}, {y_axis, a.y(), b.y()}, x_axis.size(), integrate);
        }
    }

    // Each atom contributes one unit interval per step, regardless of the number of cuts.
    const double tracks = static_cast<double>(atoms) * static_cast<double>(frames.size() - 1);
    Sum total;
    result.weights.resize(count);
    for (std::size_t i = 0; i < count; ++i)
    {
        result.weights[i] = weights[i].value() / tracks;
        total += result.weights[i];
    }
    if (!(std::abs(total.value() - 1) < 1e-12))
        throw std::invalid_argument("Sliding weights do not sum to one");
    return result;
}

SlidingBalance sliding_transfer(std::span<const double> x_axis, std::span<const double> y_axis,
                                const SlidingFrame& start, const SlidingFrame& end, double dt)
{
    const std::size_t nx = x_axis.size();
    const std::size_t count = grid_size(x_axis, y_axis);
    const std::size_t atoms = start.positions.size();
    if (!(dt > 0) || !std::isfinite(dt))
        throw std::invalid_argument("Sliding transfer requires a positive finite duration");
    check_frame(start, atoms, count);
    check_frame(end, atoms, count);

    SlidingBalance result;
    std::vector<NodeIntegral> nodes(count);
    Integrals totals;
    VectorSum expected_impulse;
    VectorSum expected_moment;
    VectorSum correction;
    VectorSum surface_origin;
    VectorSum gap_origin;
    Sum expected_heat;
    Sum work;
    for (std::size_t i = 0; i < atoms; ++i)
    {
        const Vec3& a = start.positions[i];
        const Vec3& b = end.positions[i];
        const Vec3& f0 = start.forces[i];
        const Vec3& f1 = end.forces[i];
        AxisTrack x(x_axis, a.x(), b.x());
        AxisTrack y(y_axis, a.y(), b.y());
        // Keep a small surface moment even when the atom is far above
        // the mesh. The gap and the surface have separate vertical origins.
        const double z = start.heights[x.cell() + nx * y.cell()];
        result.events += visit_segments(x, y, nx, [&](const Segment& part, const AxisTrack* cut) {
            integrate_segment(part, i, start, end, dt, z, nodes, totals);
            if (cut)
            {
                for (int d = 0; d < 3; ++d)
                {
                    if (cut->offset(f0[d], f1[d], 0) != 0)
                    {
                        ++result.loaded_events;
                        break;
                    }
                }
            }
        });

        // Endpoint half kicks differ from the integrated quadratic moment by
        // dt * (delta x cross delta f) / 6 over the whole step.
        correction.add((b - a).cross(f1 - f0), dt / 6);
        work += (f0 + f1).dot(b - a) / 2;
        expected_impulse.add(f0 + f1, dt / 2);
        // The two origins sum to the initial atom position. Check the
        // local identity before restoring global moments with the exact
        // impulse of a linear load, retaining the low parts of each product.
        expected_moment.add((b - a).cross(f1), dt / 2);
        for (const auto& force : {f0, f1})
        {
            surface_origin.add_cross({a.x(), a.y(), z}, force);
            gap_origin.add_cross({0, 0, a.z()}, force);
            gap_origin.add_cross({0, 0, -z}, force);
        }
        expected_heat += (start.heat_rates[i] + end.heat_rates[i]) * (dt / 2);
    }

    result.weights.resize(count);
    result.heat.resize(count);
    result.impulse.resize(count);
    VectorSum impulse;
    Sum heat;
    Sum weight;
    for (std::size_t i = 0; i < count; ++i)
    {
        result.weights[i] = nodes[i].weight.value() / static_cast<double>(atoms);
        result.heat[i] = nodes[i].heat.value();
        result.impulse[i] = nodes[i].impulse.value();
        impulse.add(result.impulse[i], 1);
        heat += result.heat[i];
        weight += result.weights[i];
    }
    const Vec3 local_moment = totals.surface_moment.value();
    const Vec3 local_gap = totals.gap_moment.value();
    result.surface_moment = local_moment + surface_origin.value() * (dt / 2);
    result.gap_moment = local_gap + gap_origin.value() * (dt / 2);
    result.kick_correction = correction.value();
    result.nodal_work = totals.nodal_work.value();
    result.slip_work = totals.slip_work.value();
    result.gap_work = totals.gap_work.value();
    result.work = work.value();
    result.thermal_dual = totals.thermal_dual.value();
    check_balance(weight.value(), 1);
    check_balance(heat.value(), expected_heat.value());
    check_balance(result.nodal_work + result.slip_work + result.gap_work, result.work);
    const Vec3 moment = local_moment + local_gap + result.kick_correction;
    for (int d = 0; d < 3; ++d)
    {
        if (!std::isfinite(result.surface_moment[d]) || !std::isfinite(result.gap_moment[d]))
            throw std::invalid_argument("Nonfinite sliding moment");
        check_balance(impulse.value()[d], expected_impulse.value()[d]);
        check_balance(moment[d], expected_moment.value()[d]);
    }
    if (!std::isfinite(result.thermal_dual))
        throw std::invalid_argument("Nonfinite sliding thermal dual");
    return result;
}

} // namespace ATV::cpu::multiscale::internal
