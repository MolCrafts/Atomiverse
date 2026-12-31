#pragma once
#include "atomiverse/core/dihedral_geom.h"
#include "atomiverse/core/periodic_torsion.h"

#include <type_traits>

namespace ATV::internal
{

// Geometry has already rejected vanishing plane normals. Keep separate
// products and sums here: nearly planar virials amplify rounding in F.
template <class Law>
ATV_GEOM_HD inline double cosine_force(const dihedral_geom::Geometry& g, Law law, double& f1x, double& f1y, double& f1z,
                                       double& f2x, double& f2y, double& f2z, double& f3x, double& f3y, double& f3z,
                                       double& f4x, double& f4y, double& f4z)
{
    // The first leg points from atom 2 to atom 1 in the CVFF convention.
    const double ux = -g.b1x;
    const double uy = -g.b1y;
    const double uz = -g.b1z;
    const double vx = g.b2x;
    const double vy = g.b2y;
    const double vz = g.b2z;
    const double wx = g.b3x;
    const double wy = g.b3y;
    const double wz = g.b3z;
    const double uu = ux * ux + uy * uy + uz * uz;
    const double vv = vx * vx + vy * vy + vz * vz;
    const double ww = wx * wx + wy * wy + wz * wz;
    const double su = 1 / uu;
    const double sv = 1 / vv;
    const double sw = 1 / ww;
    const double ru = sqrt(su);
    const double rw = sqrt(sw);
    const double c0 = (ux * wx + uy * wy + uz * wz) * ru * rw;
    const double lv = sqrt(vv);
    const double uv = 1 / (sqrt(uu) * lv);
    const double vw = 1 / (lv * sqrt(ww));
    const double p = (ux * vx + uy * vy + uz * vz) * uv;
    const double q = -(vx * wx + vy * wy + vz * wz) * vw;
    // Floor sin² before sqrt to include roundoff just beyond |cos| = 1.
    const double h = 1 / sqrt(fmax(1e-6, 1 - p * p));
    const double j = 1 / sqrt(fmax(1e-6, 1 - q * q));
    const double hj = h * j;
    const double hh = h * h;
    const double jj = j * j;
    const double raw = (c0 + p * q) * hj;
    const double c = fmin(1., fmax(-1., raw));
    double a = 0;
    const double energy = law(c, raw, a);
    const double ca = c * a;
    const double y = hj * a;
    const double a11 = ca * su * hh;
    const double a33 = ca * sw * jj;
    const double a22 = -sv * (2 * c0 * y - ca * (hh + jj));
    const double a12 = -uv * (p * ca * hh + q * y);
    const double a13 = -ru * rw * y;
    const double a23 = vw * (q * ca * jj + p * y);
    auto project = [&](double u, double v, double w, double& f1, double& f2, double& f3, double& f4) {
        const double middle = a12 * u + a22 * v + a23 * w;
        f1 = a11 * u + a12 * v + a13 * w;
        f4 = a13 * u + a23 * v + a33 * w;
        f2 = -middle - f1;
        f3 = middle - f4;
    };
    project(ux, vx, wx, f1x, f2x, f3x, f4x);
    project(uy, vy, wy, f1y, f2y, f3y, f4y);
    project(uz, vz, wz, f1z, f2z, f3z, f4z);
    return energy;
}

ATV_GEOM_HD inline double cvff_force(const dihedral_geom::Geometry& g, double K, int n, double sign, double& f1x,
                                     double& f1y, double& f1z, double& f2x, double& f2y, double& f2z, double& f3x,
                                     double& f3y, double& f3z, double& f4x, double& f4y, double& f4z)
{
    auto polynomial = [=](double c, double, double& a) {
        const double x = c * c;
        // 1 + T_n(c) and half its derivative. The table validates n in [0,6];
        // n = 0 keeps the start values.
        double value = 2;
        double half_derivative = 0;
        switch (n)
        {
        case 1:
            value = 1 + c;
            half_derivative = 0.5;
            break;
        case 2:
            value = 2 * x;
            half_derivative = 2 * c;
            break;
        case 3:
            value = (4 * x - 3) * c + 1;
            half_derivative = 6 * x - 1.5;
            break;
        case 4:
            value = 8 * (x - 1) * x + 2;
            half_derivative = (16 * x - 8) * c;
            break;
        case 5:
            value = ((16 * x - 20) * x + 5) * c + 1;
            half_derivative = (40 * x - 30) * x + 2.5;
            break;
        case 6:
            value = ((32 * x - 48) * x + 18) * x;
            half_derivative = (96 * (x - 1) * x + 18) * c;
            break;
        default:
            break;
        }
        a = 2 * K * sign * half_derivative;
        return K * (sign < 0 ? 2 - value : value);
    };
    return cosine_force(g, polynomial, f1x, f1y, f1z, f2x, f2y, f2z, f3x, f3y, f3z, f4x, f4y, f4z);
}

struct PeriodicView
{
    const int* offset;
    const double* K;
    const int* n;
    const double* cos_delta;
    const double* sin_delta;
    const char* active;

    [[nodiscard]] ATV_GEOM_HD bool enabled(int t) const { return active[t] != 0; }
    ATV_GEOM_HD void evaluate(int t, const dihedral_geom::Geometry& g, double& e, double& first) const
    {
        double second = 0.0;
        torsion_sum(offset[t], offset[t + 1], K, n, cos_delta, sin_delta, g.cos_phi, g.sin_phi, e, first, second);
    }
};

struct CvffView : PeriodicView
{
};

template <class Law>
ATV_GEOM_HD inline double torsion_force(const Law& law, int t, const dihedral_geom::Geometry& g, double& f1x,
                                        double& f1y, double& f1z, double& f2x, double& f2y, double& f2z, double& f3x,
                                        double& f3y, double& f3z, double& f4x, double& f4y, double& f4z)
{
    if constexpr (std::is_same_v<Law, CvffView>)
    {
        // Only a single cosine with phase 0 or π has the CVFF projection.
        // A general periodic improper must retain every term and its phase.
        const int k = law.offset[t];
        if (law.offset[t + 1] == k + 1 && law.sin_delta[k] == 0)
        {
            return cvff_force(g, law.K[k], law.n[k], law.cos_delta[k], f1x, f1y, f1z, f2x, f2y, f2z, f3x, f3y, f3z, f4x,
                              f4y, f4z);
        }
    }
    // Periodic and harmonic laws both supply a signed derivative.
    double energy = 0;
    double first = 0;
    law.evaluate(t, g, energy, first);
    dihedral_geom::forces_from_dE_dphi(g, first, f1x, f1y, f1z, f2x, f2y, f2z, f3x, f3y, f3z, f4x, f4y, f4z);
    return energy;
}
} // namespace ATV::internal
