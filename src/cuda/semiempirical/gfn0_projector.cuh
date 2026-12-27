// Included in gfn0.cu's private namespace. As in the NDDO spin solver,
// Niklasson SP2 needs only the occupied projector. Here the matrices exceed
// shared memory, so cuBLAS forms the symmetric squares.
constexpr int projection_steps = 36;

__global__ void spectral_bound(System s) {
    const int col = blockIdx.x;
    double sum = 0;
    for (int row = threadIdx.x; row < s.m; row += blockDim.x)
        sum += fabs(s.h[col * s.m + row]);
    using Reduce = cub::BlockReduce<double, 256>;
    __shared__ Reduce::TempStorage temp;
    const double bound = Reduce(temp).Sum(sum);
    if (!threadIdx.x)
        atomic_max_nonneg(s.eps, bound);
}

// eps stores the spectral bound followed by one trace per polynomial.
// The descending affine seed places the lowest eigenvalues nearest one.
__global__ void seed_density(System s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.m * s.m)
        return;
    const int row = i % s.m, col = i / s.m;
    const double h = s.h[row >= col ? i : row * s.m + col];
    const double x =
        0.5 * (double(row == col) - h / (s.eps[0] > 0 ? s.eps[0] : 1.));
    s.p[i] = x;
    if (row == col)
        atomicAdd(s.eps + 1, x);
}

__global__ void update_density(System s, int step, int* retry) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.m * s.m)
        return;
    const int row = i % s.m, col = i / s.m;
    const double square = s.w[row >= col ? i : row * s.m + col];
    const double error = s.eps[step + 1] - s.occupied;
    if (step == projection_steps) {
        if (!(fabs(square - s.p[i]) <= 2e-14 && fabs(error) <= 1e-10))
            atomicExch(retry, 1);
        return;
    }
    // Alternate near the target to avoid amplifying roundoff at either end.
    const bool lower = fabs(error) < 1e-10 ? (step & 1) : error > 0;
    const double x = lower ? square : 2 * s.p[i] - square;
    s.p[i] = x;
    if (row == col)
        atomicAdd(s.eps + step + 2, x);
}

__global__ void spin_density(System s, const int* retry) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.m * s.m)
        return;
    const int row = i % s.m, col = i / s.m;
    s.p[i] = 2 * (*retry ? s.w[row >= col ? i : row * s.m + col] : s.p[i]);
}

__global__ void band_energy(System s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < s.m)
        atomicAdd(s.energy, s.w[i * (s.m + 1)]);
}
