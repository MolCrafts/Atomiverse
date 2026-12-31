/// @file cpu/multiscale/internal/eam_work.cpp
#include "atomiverse/cpu/multiscale/internal/eam_work.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

#include "eam_switch.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{

// Positive abscissae and weights on [-1, 1].
using Point = std::pair<double, double>;
constexpr std::array<Point, 4> gauss8{{{.183434642495649805, .362683783378361983},
                                       {.525532409916328986, .313706645877887287},
                                       {.796666477413626740, .222381034453374471},
                                       {.960289856497536232, .101228536290376259}}};
constexpr std::array<Point, 8> gauss16{{{.0950125098376374402, .189450610455068496},
                                        {.281603550779258913, .182603415044923589},
                                        {.458016777657227386, .169156519395002538},
                                        {.617876244402643748, .149595988816576732},
                                        {.755404408355003034, .124628971255533872},
                                        {.865631202387831744, .0951585116824927848},
                                        {.944575023073232576, .0622535239386478929},
                                        {.989400934991649933, .0271524594117540949}}};

struct Time
{
    double high, low;

    [[nodiscard]] Time advance(double step) const
    {
        const double delta = low + step;
        const double sum = high + delta;
        return {sum, delta - (sum - high)};
    }

    [[nodiscard]] Vec3 position(const BondDrift& bond) const
    {
        const Vec3 d = bond.end - bond.start;
        const Vec3 x = high <= .5 ? bond.start + d * high : bond.end + d * (high - 1);
        return x + d * low;
    }
};

struct Site
{
    std::vector<const BondDrift*> active;
    std::vector<const BondEvent*> events;
};

struct Sample
{
    double raw, smooth;           // Site energies [eV].
    double raw_rate, smooth_rate; // Negative internal powers per unit path time.
    bool dilute;
};

struct Integral
{
    const EAMPotential& potential;
    const BondPath& path;
    std::span<const Point> rule;
    double shift;

    // Membership is constant on the open panel. At either end use its interior limit.
    [[nodiscard]] Sample sample(const Site& site, Time time) const
    {
        const double width = path.cutoff() - path.inner();
        double rho = 0;
        double pair = 0;
        double drho = 0;
        double dpair = 0;
        double rho_s = 0;
        double pair_s = 0;
        double drho_s = 0;
        double dpair_s = 0;
        for (const auto* bond : site.active)
        {
            const Vec3 x = time.position(*bond);
            const double r = x.norm();
            const double dr = x.dot(bond->end - bond->start) / r;
            const double f = potential.f(r);
            const double df = potential.df(r) * dr;
            const double p = potential.phi(r) - shift;
            const double dp = potential.dphi(r) * dr;
            rho += f;
            pair += p;
            drho += df;
            dpair += dp;

            const auto [w, slope] = switching(path.cutoff() - r, width);
            const double dw = slope * dr;
            rho_s += w * f;
            pair_s += w * p;
            drho_s += w * df + dw * f;
            dpair_s += w * dp + dw * p;
        }
        const double raw = .5 * pair + potential.F(rho);
        const double smooth = .5 * pair_s + potential.F(rho_s);
        const double raw_rate = .5 * dpair + potential.dF(rho) * drho;
        const double smooth_rate = .5 * dpair_s + potential.dF(rho_s) * drho_s;
        if (!(std::isfinite(raw) && std::isfinite(smooth) && std::isfinite(raw_rate) && std::isfinite(smooth_rate)))
            throw std::invalid_argument("Nonfinite EAM site energy or power");
        return {raw, smooth, raw_rate, smooth_rate, rho_s <= std::numeric_limits<double>::epsilon() * rho};
    }

    void panel(const Site& site, Time begin, double width, const Sample& left, const Sample& right, int depth,
               SiteWork& result) const
    {
        double raw = 0;
        double smooth = 0;
        for (auto [x, weight] : rule)
        {
            for (double sign : {-1., 1.})
            {
                double u = .5 * (1 + sign * x);
                double jacobian = 1;
                // At a first or last neighbor the switched density vanishes cubically.
                // Square the distance to that end to regularize the square-root embedding.
                if (left.dilute && right.dilute)
                {
                    jacobian = 6 * u * (1 - u);
                    u = u * u * (3 - 2 * u);
                }
                else if (left.dilute || right.dilute)
                {
                    jacobian = 2 * u;
                    u = left.dilute ? u * u : 1 - u * u;
                }
                const auto value = sample(site, begin.advance(width * u));
                const double factor = .5 * width * weight * jacobian;
                raw += factor * value.raw_rate;
                smooth += factor * value.smooth_rate;
            }
        }

        // The one-sided energy changes check convergence only. Return the integrated rates.
        if (std::abs(raw - (right.raw - left.raw)) <= 3e-14 && std::abs(smooth - (right.smooth - left.smooth)) <= 3e-14)
        {
            result.raw += raw;
            result.smooth += smooth;
            return;
        }
        if (depth == 30 || !(width / 2 > 0))
            throw std::invalid_argument("Unresolved EAM work quadrature");
        const Time mid = begin.advance(width / 2);
        const auto center = sample(site, mid);
        panel(site, begin, width / 2, left, center, depth + 1, result);
        panel(site, mid, width / 2, center, right, depth + 1, result);
    }

    void interval(const Site& site, Time begin, Time end, SiteWork& result) const
    {
        if (site.active.empty() || (begin.high == end.high && begin.low == end.low))
            return;
        const double width = (end.high - begin.high) + (end.low - begin.low);
        if (!(width > 0))
            throw std::invalid_argument("Unresolved EAM event interval");
        panel(site, begin, width, sample(site, begin), sample(site, end), 0, result);
    }

    [[nodiscard]] SiteWork integrate(Site& site) const
    {
        SiteWork result{};
        Time begin{0, 0};
        auto it = site.events.begin();
        while (it != site.events.end())
        {
            const Time end{(*it)->time, (*it)->offset};
            interval(site, begin, end, result);
            auto first = it;
            int entering = 0;
            int leaving = 0;
            do
            {
                const auto& event = **it;
                if (event.radius == path.cutoff() && event.change < 0)
                {
                    std::erase(site.active, &path.bonds()[event.bond]);
                    ++leaving;
                }
                if (event.radius == path.cutoff() && event.change > 0)
                    ++entering;
                ++it;
            } while (it != site.events.end() && (*it)->time == end.high && (*it)->offset == end.low);

            // At the hard cutoff only the embedding term jumps. All changing
            // bonds share f(rc). Rationalize the difference of the two roots.
            if (entering != leaving)
            {
                double background = 0;
                for (const auto* bond : site.active)
                    background += potential.f(end.position(*bond).norm());
                const double f = potential.f(path.cutoff());
                const double denominator = std::sqrt(background + entering * f) + std::sqrt(background + leaving * f);
                result.jump += potential.F(1) * ((entering - leaving) * f / denominator);
            }
            for (; first != it; ++first)
            {
                if ((*first)->radius == path.cutoff() && (*first)->change > 0)
                    site.active.push_back(&path.bonds()[(*first)->bond]);
            }
            begin = end;
        }
        interval(site, begin, {1, 0}, result);
        if (!(std::isfinite(result.jump) && std::isfinite(result.raw) && std::isfinite(result.smooth)))
            throw std::invalid_argument("Nonfinite EAM work");
        return result;
    }
};

} // namespace

std::vector<SiteWork> integrate_eam(const EAMPotential& potential, const BondPath& path, int order)
{
    if (order != 8 && order != 16)
        throw std::invalid_argument("Expected Gauss-Legendre order 8 or 16");
    if (path.cutoff() - path.inner() < path.cutoff() * minimum_switch_fraction)
        throw std::invalid_argument("EAM work: switching width must be at least cutoff / 4096");
    const double shift = potential.phi(path.cutoff());
    if (!std::isfinite(shift))
        throw std::invalid_argument("Nonfinite EAM pair shift");

    std::vector<Site> sites(path.sites());
    const double rc2 = path.cutoff() * path.cutoff();
    for (const auto& bond : path.bonds())
    {
        if (bond.start.norm_squared() < rc2)
        {
            for (int i : {bond.i, bond.j})
                sites[i].active.push_back(&bond);
        }
    }
    for (const auto& event : path.events())
    {
        const auto& bond = path.bonds()[event.bond];
        for (int i : {bond.i, bond.j})
            sites[i].events.push_back(&event);
    }

    const Integral integral{potential, path,
                            order == 8 ? std::span<const Point>(gauss8) : std::span<const Point>(gauss16), shift};
    std::vector<SiteWork> result;
    result.reserve(sites.size());
    for (auto& site : sites)
        result.push_back(integral.integrate(site));
    return result;
}

} // namespace ATV::cpu::multiscale::internal
