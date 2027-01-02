/// @brief Pulay mixing of atomic or shell populations.
#pragma once

namespace ATV::cuda::semiempirical::internal
{
// Bounded bordered system. Match ChargeMixer's pivot floor and
// discard only the oldest residual on a rank-deficient history.
template <int MaxHistory, class State>
__device__ bool coefficients(State& st, int depth)
{
    int m = st.count;
    double a[MaxHistory + 1][MaxHistory + 2] = {};
    double scale = 0;
    for (int i = 0; i < m; ++i)
    {
        for (int j = 0; j < m; ++j)
        {
            a[i][j] = st.gram[(st.first + i) % depth][(st.first + j) % depth];
            scale = fmax(scale, fabs(a[i][j]));
        }
        a[m][i] = a[i][m] = -1;
    }
    // Normalize only the local Gram copy. The ring stores raw dot products.
    if (!(scale > 0) || !isfinite(scale))
        return false;
    for (int i = 0; i < m; ++i)
    {
        for (int j = 0; j < m; ++j)
            a[i][j] /= scale;
    }
    a[m][m + 1] = -1;
    for (int c = 0; c <= m; ++c)
    {
        int p = c;
        for (int r = c + 1; r <= m; ++r)
        {
            if (fabs(a[r][c]) > fabs(a[p][c]))
                p = r;
        }
        if (fabs(a[p][c]) < 1e-14)
            return false;
        for (int j = c; j <= m + 1; ++j)
        {
            double tmp = a[p][j];
            a[p][j] = a[c][j];
            a[c][j] = tmp;
        }
        for (int r = c + 1; r <= m; ++r)
        {
            double f = a[r][c] / a[c][c];
            for (int j = c + 1; j <= m + 1; ++j)
                a[r][j] -= f * a[c][j];
        }
    }
    for (int i = m; i >= 0; --i)
    {
        double x = a[i][m + 1];
        for (int j = i + 1; j <= m; ++j)
            x -= a[i][j] * st.coef[j];
        st.coef[i] = x / a[i][i];
        if (!isfinite(st.coef[i]))
            return false;
    }
    return true;
}
} // namespace ATV::cuda::semiempirical::internal
