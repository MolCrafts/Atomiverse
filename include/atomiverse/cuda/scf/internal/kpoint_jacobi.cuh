#pragma once
#include <thrust/complex.h>

namespace ATV::cuda::scf::internal
{
// Cyclic Jacobi rotation of an m by m Hermitian matrix with leading
// dimension n. Columns of v follow ascending eigenvalue order.
__device__ inline void kpoint_jacobi(thrust::complex<double>* h, thrust::complex<double>* v, int n, int m, int* failed)
{
    using Z = thrust::complex<double>;
    double scale = 1;
    for (int i = 0; i < m; i++)
    {
        scale = fmax(scale, fabs(h[i * n + i].real()));
        for (int j = 0; j < m; j++)
            v[i * n + j] = Z(i == j ? 1. : 0., 0);
    }
    for (int sweep = 0; sweep < 32; sweep++)
    {
        bool changed = false;
        for (int p = 0; p < m; p++)
        {
            for (int q = p + 1; q < m; q++)
            {
                Z z = h[q * n + p];
                double r = abs(z);
                if (r <= 1e-15 * scale)
                    continue;
                changed = true;
                double d = (h[q * n + q].real() - h[p * n + p].real()) * 0.5;
                double t = copysign(r / (fabs(d) + hypot(d, r)), d);
                double c = rsqrt(1 + t * t);
                Z s = z * (t * c / r);
                for (int i = 0; i < m; i++)
                {
                    if (i != p && i != q)
                    {
                        Z u = h[p * n + i];
                        Z w = h[q * n + i];
                        h[p * n + i] = c * u - conj(s) * w;
                        h[q * n + i] = s * u + c * w;
                        h[i * n + p] = conj(h[p * n + i]);
                        h[i * n + q] = conj(h[q * n + i]);
                    }
                    Z u = v[p * n + i];
                    Z w = v[q * n + i];
                    v[p * n + i] = c * u - conj(s) * w;
                    v[q * n + i] = s * u + c * w;
                }
                h[p * n + p] = Z(h[p * n + p].real() - t * r, 0);
                h[q * n + q] = Z(h[q * n + q].real() + t * r, 0);
                h[p * n + q] = h[q * n + p] = Z{};
            }
        }
        if (!changed)
            break;
    }
    for (int i = 0; i < m; i++)
    {
        for (int j = 0; j < m; j++)
        {
            double r = abs(h[i * n + j]);
            if (!isfinite(r) || (i != j && r > 1e-12 * scale))
                atomicExch(failed, 1);
        }
        // Stable band order within each k point.
        for (int j = i; j > 0 && h[j * n + j].real() < h[(j - 1) * n + j - 1].real(); j--)
        {
            Z z = h[j * n + j];
            h[j * n + j] = h[(j - 1) * n + j - 1];
            h[(j - 1) * n + j - 1] = z;
            for (int l = 0; l < m; l++)
            {
                z = v[j * n + l];
                v[j * n + l] = v[(j - 1) * n + l];
                v[(j - 1) * n + l] = z;
            }
        }
    }
}
} // namespace ATV::cuda::scf::internal
