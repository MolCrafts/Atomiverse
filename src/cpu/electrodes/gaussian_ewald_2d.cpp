#include "atomiverse/cpu/electrodes/internal/gaussian_ewald_2d.h"
#include "atomiverse/core/ewald_2d.h"
#include "atomiverse/cpu/potentials/ewald_erfc.h"
#include "atomiverse/cpu/potentials/gaussian_charge.h"

#include <algorithm>
#include <numbers>

namespace ATV::cpu::electrodes::internal
{
GaussianEwald2D::GaussianEwald2D(double lx, double ly, double alpha, double cutoff, double accuracy, double min_eta)
    : lx_(lx), ly_(ly), a_(alpha), weight_(2 * units::pi / (lx * ly))
{
    longrange::internal::validate_split(alpha, cutoff, accuracy);
    // Include all images needed by the broadest Gaussian, even beyond the requested minimum cutoff.
    radius_ = std::max(cutoff, std::sqrt(-std::log(accuracy)) / std::min(alpha, min_eta / std::numbers::sqrt2));
    if (!(radius_ / std::min(lx, ly) < std::numeric_limits<int>::max() - 2))
        throw std::invalid_argument("ConstPotBO: invalid image range");
    nx_ = std::ceil(radius_ / lx);
    ny_ = std::ceil(radius_ / ly);
    for (auto p : longrange::SlabQuadrature(lx, ly, 0, alpha, accuracy).modes)
    {
        if (p.x > 0 || (p.x == 0 && p.y > 0))
            modes_.push_back({p.x, p.y, std::sqrt(p.square), p.gaussian});
    }
    // Parry's exp(±gz) erfc(g/(2a) ± az) depends on the length g alone at fixed z.
    // Group the modes once so each pair evaluates these factors once per shell.
    std::ranges::sort(modes_, {}, &Mode::g);
}

SlabPair GaussianEwald2D::pair(Position i, Position j, double ei, double ej, bool self) const
{
    const double dx = std::remainder(i[0] - j[0], lx_);
    const double dy = std::remainder(i[1] - j[1], ly_);
    const double z = i[2] - j[2];
    const double root = std::sqrt(units::pi);
    const double a = a_;
    const double az = a * z;
    const double b = GaussianChargeKernel::both_point(ei, ej) ? 0 : GaussianChargeKernel::eta_eff(ei, ej);
    SlabPair out;
    auto& f = out.force;
    auto& v = out.virial;
    const double normal = std::exp(-az * az);
    out.value = -weight_ * (z * std::erf(az) + normal / (a * root));
    v[0] = v[1] = out.value;
    f[2] = weight_ * std::erf(az);
    const auto add_force = [&](double x, double y, double coeff) {
        f[0] += x * coeff;
        f[1] += y * coeff;
        f[2] += z * coeff;
        v[0] += x * x * coeff;
        v[1] += y * y * coeff;
        v[3] += x * y * coeff;
    };
    const auto scalar_image = [&](double x, double y, double s) {
        double coeff = 0;
        if ((b != 0.0) && s * std::max(a * a, b * b) < 1e-4)
        {
            // erf(cr)/r and -2 d/d(r²), regular through exact overlap.
            for (double c : {b, -a})
            {
                double t = s * c * c;
                out.value += 2 * c / root * (1 - t * (1. / 3 - t * (.1 - t / 42)));
                coeff += 4 * c * c * c / root * (1. / 3 - t * (.2 - t * (1. / 14 - t / 54)));
            }
        }
        else
        {
            double r = std::sqrt(s);
            double u = (std::erfc(a * r) - ((b != 0.0) ? std::erfc(b * r) : 0)) / r;
            out.value += u;
            coeff = (u + 2 / root * (a * std::exp(-a * a * s) - b * std::exp(-b * b * s))) / s;
        }
        add_force(x, y, coeff);
    };
    // Batch the screened point-ion factors across images, summing in lattice order.
    // Keep the scalar Gaussian overlap limit, self subtraction and incomplete tail.
    constexpr int width = xsimd::batch<double>::size;
    double xs[width];
    double ys[width];
    double r2[width];
    int pending = 0;
    for (int h = -nx_; h <= nx_; ++h)
    {
        for (int k = -ny_; k <= ny_; ++k)
        {
            const double x = dx + h * lx_;
            const double y = dy + k * ly_;
            const double s = x * x + y * y + z * z;
            if (s > radius_ * radius_)
                continue;
            if (self && h == 0 && k == 0)
            {
                out.value += ((ei != 0.0) ? GaussianChargeKernel::self_greens(ei) : 0) - 2 * a / root;
                continue;
            }
            if ((s == 0.0) && (b == 0.0))
                throw std::invalid_argument("ConstPotBO: coincident point ions");
            if (b != 0.0 || self)
            {
                scalar_image(x, y, s);
                continue;
            }
            xs[pending] = x;
            ys[pending] = y;
            r2[pending++] = s;
            if (pending != width)
                continue;
            double energy[width];
            double coeff[width];
            md::ewald_pair_factors(r2, width, a, energy, coeff);
            for (int lane = 0; lane < width; ++lane)
            {
                out.value += energy[lane];
                add_force(xs[lane], ys[lane], coeff[lane]);
            }
            pending = 0;
        }
    }
    for (int lane = 0; lane < pending; ++lane)
        scalar_image(xs[lane], ys[lane], r2[lane]);
    for (auto mode = modes_.begin(); mode != modes_.end();)
    {
        const double g = mode->g;
        const double gaussian = mode->gaussian;
        const double u = g / (2 * a);
        const double common = normal * gaussian;
        // exp(±gz) erfc(u±az). For a large positive argument use
        // exp(-u²-az²) erfcx(u±az) with the asymptotic series.
        auto wave = [&](double t, double exponent) {
            if (t < 25)
                return std::exp(exponent) * std::erfc(t);
            double q = .5 / (t * t);
            double term = 1;
            double sum = 1;
            for (int n = 1; n <= 7; ++n)
            {
                term *= -q * (2 * n - 1);
                sum += term;
            }
            return common * sum / (root * t);
        };
        double p = wave(u + az, g * z);
        double m = wave(u - az, -g * z);
        // Keep each direction's phase and strain. Check both stored factors
        // since distinct squared lengths can round to the same square root.
        do
        {
            const double x = mode->x;
            const double y = mode->y;
            const double phase = x * dx + y * dy;
            double w = weight_ * std::cos(phase);
            double energy = w * (p + m) / g;
            out.value += energy;
            double force = weight_ * std::sin(phase) * (p + m) / g;
            f[0] += x * force;
            f[1] += y * force;
            f[2] -= w * (p - m);
            // Planar strain changes area and reciprocal length at fixed phase.
            double strain = (w * (z * (p - m) - 2 * common / (a * root)) - energy) / (g * g);
            v[0] += energy + x * x * strain;
            v[1] += energy + y * y * strain;
            v[3] += x * y * strain;
            ++mode;
        } while (mode != modes_.end() && mode->g == g && mode->gaussian == gaussian);
    }
    v[2] = z * f[2];
    v[4] = z * f[0];
    v[5] = z * f[1];
    return out;
}
} // namespace ATV::cpu::electrodes::internal
