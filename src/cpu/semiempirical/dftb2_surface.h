/// @file src/cpu/semiempirical/dftb2_surface.h
/// @brief Accessible area of intersecting probe-inflated spheres and its shape derivative.
#pragma once

#include "atomiverse/core/vec3.h"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <utility>
#include <vector>

namespace ATV::cpu::semiempirical::internal::dftb2
{
/// The neighbour j covers the cap u.n > h on the unit sphere about i.
/// Integrate only the arcs that no other cap covers (Lee-Richards surface).
class AccessibleSurface
{
  public:
    void reserve(std::size_t n)
    {
        caps_.reserve(n);
        covered_.reserve(2 * n);
    }

    void start(double radius)
    {
        radius_ = radius;
        buried_ = false;
        caps_.clear();
    }

    void cover(int j, const Vec3& displacement, double d, double radius)
    {
        if (d + radius_ <= radius)
            buried_ = true;
        if (buried_ || d + radius <= radius_ || d >= radius + radius_)
            return;
        const double h = (d * d + (radius_ - radius) * (radius_ + radius)) / (2 * radius_ * d);
        caps_.push_back({j, displacement / d, d, h});
    }

    double accumulate(int i, double tension, std::vector<Vec3>& force)
    {
        if (buried_ || tension == 0.)
            return 0.;
        const double scale = tension * radius_ * radius_;
        if (caps_.empty())
            return 2 * turn * scale;

        // Stokes' theorem: integrate (p x u).du/(1+p.u) clockwise.
        // The singular pole -p lies strictly inside the first excluded cap.
        const Vec3 p = caps_.front().normal * -1.;
        double area = 0.;
        for (const auto& cap : caps_)
        {
            const auto& [j, normal, distance, h] = cap;
            const double c = normal.dot(p);
            const auto projection = p - normal * c;
            const auto axis = std::abs(normal.x()) < .8 ? Vec3::unit_x() : Vec3::unit_y();
            const auto v =
                projection.norm_squared() > 1e-24 ? projection.normalized() : normal.cross(axis).normalized();
            const auto w = normal.cross(v);
            const double rho = std::sqrt(std::max(0., 1 - h * h));
            if (!clip(cap, v, w, rho))
                continue;
            // u = h n + rho (v cos t + w sin t). The solid-angle integrand
            // is h - (h+c)/(1+h*c+rho*|projection| cos t).
            const double a = 1 + h * c;
            const double b = rho * projection.norm();
            auto arc = [&](double lo, double hi) {
                if (hi <= lo)
                    return;
                const double half = .5 * (hi - lo);
                const double angle =
                    std::atan2(std::abs(h + c) * std::sin(half), a * std::cos(half) + b * std::cos(.5 * (hi + lo)));
                area += h * (hi - lo) - std::copysign(2 * angle, h + c);

                // Moving a boundary sweeps dh - u.dn per radian of exposed arc.
                const auto transverse = v * (std::sin(hi) - std::sin(lo)) + w * (std::cos(lo) - std::cos(hi));
                const auto f =
                    (normal * ((distance / radius_ - h) * (hi - lo)) - transverse * rho) * (scale / distance);
                force[i] = force[i] + f;
                force[j] = force[j] - f;
            };
            double start = 0.;
            for (const auto& [lo, hi] : covered_)
            {
                arc(start, lo);
                start = std::max(start, hi);
            }
            arc(start, turn);
        }
        return scale * area;
    }

  private:
    struct Cap
    {
        int atom;
        Vec3 normal;
        double distance, height;
    };
    static constexpr double turn = 2 * std::numbers::pi;

    bool clip(const Cap& cap, const Vec3& v, const Vec3& w, double rho)
    {
        covered_.clear();
        for (const auto& other : caps_)
        {
            if (&other == &cap)
                continue;
            const double x = rho * v.dot(other.normal);
            const double y = rho * w.dot(other.normal);
            const double amplitude = std::sqrt(x * x + y * y);
            const double threshold = other.height - cap.height * cap.normal.dot(other.normal);
            if (threshold >= amplitude)
                continue;
            if (threshold <= -amplitude)
                return false;
            const double width = std::acos(threshold / amplitude);
            double centre = std::atan2(y, x);
            if (centre < 0.)
                centre += turn;
            const double lo = centre - width;
            const double hi = centre + width;
            if (lo < 0.)
                covered_.emplace_back(turn + lo, turn);
            if (hi > turn)
                covered_.emplace_back(0., hi - turn);
            covered_.emplace_back(std::max(0., lo), std::min(turn, hi));
        }
        std::ranges::sort(covered_);
        return true;
    }
    double radius_ = 0.;
    bool buried_ = false;
    std::vector<Cap> caps_;
    std::vector<std::pair<double, double>> covered_;
};
} // namespace ATV::cpu::semiempirical::internal::dftb2
