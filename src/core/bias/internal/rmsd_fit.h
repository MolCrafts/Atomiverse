#pragma once

#include <algorithm>
#include <cfloat>
#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_RMSD_HD __host__ __device__
#else
#define ATV_RMSD_HD
#endif

namespace ATV::bias::internal
{

// Mean squares below 1e-20 nm² count as zero RMSD with zero gradient.
ATV_RMSD_HD inline double rmsd_from_mean_square(double square_angstroms)
{
    return square_angstroms < 1e-18 ? 0 : sqrt(square_angstroms);
}

// C = sum(current * reference^T). Return the proper rotation reference -> current.
// A zero covariance leaves every rotation optimal, so choose the identity.
ATV_RMSD_HD inline bool rmsd_fit(const double c[3][3], double rotation[3][3])
{
    double scale = 0;
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            const double v = fabs(c[i][j]);
            if (!(v <= DBL_MAX))
                return false;
            scale = std::max(v, scale);
        }
    }
    double a[4][4]{};
    double q[4][4]{};
    for (int i = 0; i < 4; ++i)
        q[i][i] = 1;
    if (scale > 0)
    {
        const double trace = c[0][0] / scale + c[1][1] / scale + c[2][2] / scale;
        a[0][0] = trace;
        for (int i = 0; i < 3; ++i)
        {
            const int j = (i + 1) % 3;
            const int k = (i + 2) % 3;
            a[0][i + 1] = a[i + 1][0] = c[j][k] / scale - c[k][j] / scale;
            for (int m = 0; m < 3; ++m)
                a[i + 1][m + 1] = c[i][m] / scale + c[m][i] / scale;
            a[i + 1][i + 1] -= trace;
        }
    }

    // Cyclic symmetric Jacobi sweeps. Scaling bounds the matrix entries by 3.
    for (int sweep = 0;; ++sweep)
    {
        bool changed = false;
        for (int i = 0; i < 3; ++i)
        {
            for (int j = i + 1; j < 4; ++j)
            {
                const double b = a[i][j];
                if (fabs(b) <= DBL_EPSILON)
                    continue;
                changed = true;
                const double d = (a[j][j] - a[i][i]) * 0.5;
                const double t = b / (d + copysign(sqrt(d * d + b * b), d));
                const double cs = 1 / sqrt(1 + t * t);
                const double sn = t * cs;
                a[i][i] -= t * b;
                a[j][j] += t * b;
                a[i][j] = a[j][i] = 0;
                for (int k = 0; k < 4; ++k)
                {
                    if (k != i && k != j)
                    {
                        const double u = a[k][i];
                        const double v = a[k][j];
                        a[k][i] = a[i][k] = cs * u - sn * v;
                        a[k][j] = a[j][k] = sn * u + cs * v;
                    }
                    const double u = q[k][i];
                    const double v = q[k][j];
                    q[k][i] = cs * u - sn * v;
                    q[k][j] = sn * u + cs * v;
                }
            }
        }
        if (!changed)
            break;
        if (sweep == 15)
            return false;
    }
    int best = 0;
    for (int i = 1; i < 4; ++i)
    {
        if (a[i][i] > a[best][best])
            best = i;
    }
    double norm2 = 0;
    for (auto& i : q)
        norm2 += i[best] * i[best];
    // The eigenvector rotates current onto reference. Conjugate for the inverse.
    const double inv = 1 / sqrt(norm2);
    const double w = q[0][best] * inv;
    const double x = -q[1][best] * inv;
    const double y = -q[2][best] * inv;
    const double z = -q[3][best] * inv;
    rotation[0][0] = 1 - 2 * (y * y + z * z);
    rotation[0][1] = 2 * (x * y - w * z);
    rotation[0][2] = 2 * (x * z + w * y);
    rotation[1][0] = 2 * (x * y + w * z);
    rotation[1][1] = 1 - 2 * (x * x + z * z);
    rotation[1][2] = 2 * (y * z - w * x);
    rotation[2][0] = 2 * (x * z - w * y);
    rotation[2][1] = 2 * (y * z + w * x);
    rotation[2][2] = 1 - 2 * (x * x + y * y);
    return true;
}

} // namespace ATV::bias::internal
#undef ATV_RMSD_HD
