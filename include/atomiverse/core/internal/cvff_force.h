/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */
// Adapted from LAMMPS src/MOLECULE/improper_cvff.cpp,
// ImproperCvff::compute, stable_22Jul2025 (c7ae612a9497).
#pragma once
#include "atomiverse/core/dihedral_geom.h"

namespace ATV::internal {

// Geometry has already rejected vanishing plane normals. Keep separate
// products and sums here: nearly planar virials amplify rounding in F.
ATV_GEOM_HD inline double cvff_force(const dihedral_geom::Geometry& g, double K,
                                     int n, double sign, double& f1x,
                                     double& f1y, double& f1z, double& f2x,
                                     double& f2y, double& f2z, double& f3x,
                                     double& f3y, double& f3z, double& f4x,
                                     double& f4y, double& f4z) {
    // The first leg points from atom 2 to atom 1 in the CVFF convention.
    const double ux = -g.b1x, uy = -g.b1y, uz = -g.b1z;
    const double vx = g.b2x, vy = g.b2y, vz = g.b2z;
    const double wx = g.b3x, wy = g.b3y, wz = g.b3z;
    const double uu = ux * ux + uy * uy + uz * uz,
                 vv = vx * vx + vy * vy + vz * vz,
                 ww = wx * wx + wy * wy + wz * wz;
    const double su = 1 / uu, sv = 1 / vv, sw = 1 / ww;
    const double ru = sqrt(su), rw = sqrt(sw);
    const double c0 = (ux * wx + uy * wy + uz * wz) * ru * rw;
    const double lv = sqrt(vv);
    const double uv = 1 / (sqrt(uu) * lv), vw = 1 / (lv * sqrt(ww));
    const double p = (ux * vx + uy * vy + uz * vz) * uv;
    const double q = -(vx * wx + vy * wy + vz * wz) * vw;
    // Floor sin² before sqrt to include roundoff just beyond |cos| = 1.
    const double h = 1 / sqrt(fmax(1e-6, 1 - p * p)),
                 j = 1 / sqrt(fmax(1e-6, 1 - q * q));
    const double hj = h * j, hh = h * h, jj = j * j;
    const double c = fmin(1., fmax(-1., (c0 + p * q) * hj));
    const double x = c * c;
    // 1 + T_n(c) and half its derivative. The table validates n in [0,6].
    double value = 2, half_derivative = 0;
    switch (n) {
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
    }
    const double a = 2 * K * sign * half_derivative;
    const double ca = c * a, y = hj * a;
    const double a11 = ca * su * hh, a33 = ca * sw * jj;
    const double a22 = -sv * (2 * c0 * y - ca * (hh + jj));
    const double a12 = -uv * (p * ca * hh + q * y);
    const double a13 = -ru * rw * y;
    const double a23 = vw * (q * ca * jj + p * y);
    auto project = [&](double u, double v, double w, double& f1, double& f2,
                       double& f3, double& f4) {
        const double middle = a12 * u + a22 * v + a23 * w;
        f1 = a11 * u + a12 * v + a13 * w;
        f4 = a13 * u + a23 * v + a33 * w;
        f2 = -middle - f1;
        f3 = middle - f4;
    };
    project(ux, vx, wx, f1x, f2x, f3x, f4x);
    project(uy, vy, wy, f1y, f2y, f3y, f4y);
    project(uz, vz, wz, f1z, f2z, f3z, f4z);
    return K * (sign < 0 ? 2 - value : value);
}
} // namespace ATV::internal
