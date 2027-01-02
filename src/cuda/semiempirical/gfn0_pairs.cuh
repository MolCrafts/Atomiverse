/// @file src/cuda/semiempirical/gfn0_pairs.cuh
/// GFN0 pair terms in atomic units. Included inside the solver's private namespace.
#pragma once

struct PairAtom
{
    int z;
    double rcov, chi, kcn, alp2, diagonal;
    double en, alpha, zeff;
    double srb_en, r0, cnfak, pauling;
    // Updated once per geometry, before the EEQ solve overwrites its RHS.
    double dcut, rhs, drhs;
};

constexpr double kPairSqrtPi = 1.7724538509055160273;
constexpr double kCnSteepness = 7.5;

void setup_pairs(std::vector<PairAtom>& atoms, const std::vector<const Gfn0Element*>& elements)
{
    atoms.resize(elements.size());
    for (std::size_t i = 0; i < elements.size(); ++i)
    {
        const auto& e = *elements[i];
        auto& a = atoms[i];
        a.z = e.z;
        a.rcov = e.rcov_d3_ang;
        a.chi = e.eeq_chi;
        a.kcn = e.eeq_kcn;
        a.alp2 = e.eeq_alp * e.eeq_alp;
        a.diagonal = 2.0 / kPairSqrtPi * (std::sqrt(0.5) / e.eeq_alp) + e.eeq_gam;
        a.en = e.en_ham;
        a.alpha = e.rep_alpha;
        a.zeff = e.zeff;
        a.srb_en = e.srb_en;
        a.r0 = e.srb_r0;
        a.cnfak = e.srb_cnfak;
        // SRB uses Pauling values distinct from the Hamiltonian EN.
        a.pauling = basis::pauling_en(a.z);
    }
}

// One warp owns atom i and visits its neighbours in tiles of 32. Directed
// pairs permit coalesced J(:,i) stores and a single writer for each gradient.
constexpr int kPairWidth = warp::kSubgroupSize;
using PairReduce = cub::WarpReduce<double, kPairWidth>;

__device__ double pair_sum(double v)
{
    __shared__ PairReduce::TempStorage storage[4];
    const double sum = PairReduce(storage[threadIdx.x / kPairWidth]).Sum(v);
    warp::sync(); // The same temporary storage is reused for each component.
    return sum;
}

__device__ void add_pair_gradient(const System& s, int i, const double* g)
{
    for (int k = 0; k < 3; ++k)
    {
        const double total = pair_sum(g[k]);
        if (threadIdx.x % kPairWidth == 0)
            s.grad[k * s.n + i] += total;
    }
}

struct PairDistance
{
    double d[3], r2 = 0;
    __device__ PairDistance(const System& s, int i, int j)
    {
        for (int k = 0; k < 3; ++k)
        {
            d[k] = s.xyz[k * s.n + i] - s.xyz[k * s.n + j];
            r2 += d[k] * d[k];
        }
    }
};

// Compact each directed tile row in Frame order of the central atom.
// EEQ is unscreened at long range. A missing mask bit or a partner only
// inside the skin invalidates the entire solve, including its derivatives.
__global__ void pair_setup(System s, PairAtom* a, PairList list)
{
    static_assert(kPairWidth == kNeighborClusterSize);
    const int slot = blockIdx.x * 4 + threadIdx.x / kPairWidth;
    const int lane = warp::lane();
    if (slot >= s.n)
        return;
    const int i = list.cl_orig_index[slot];
    if (i < 0 || i >= s.n)
    {
        if (lane == 0)
            atomicCAS(s.error, 0, 6);
        return;
    }
    const int cluster = slot / kPairWidth;
    const std::size_t ld = s.n + 1;
    int size = 0;
    double count = 0;
    for (int tile = list.cl_row_ptr[cluster]; tile < list.cl_row_ptr[cluster + 1]; ++tile)
    {
        const int j = list.cl_orig_index[list.cl_col_idx[tile] * kPairWidth + lane];
        const auto mask =
            cluster_mask_jbits(list.cl_mask, tile, slot % kPairWidth) & warp::ballot(j >= 0 && j < s.n && j != i);
        const auto bit = warp::lane_bit(lane);
        const int offset = size + warp::popcount(mask & (bit - 1));
        size += warp::popcount(mask);
        if (!(mask & bit) || offset >= s.n - 1)
            continue;
        s.partners[i * s.n + offset] = j;
        const PairDistance p(s, i, j);
        if (p.r2 == 0 || !isfinite(p.r2))
        {
            atomicCAS(s.error, 0, 1);
            s.j[i * ld + j] = 0;
            continue;
        }
        if (p.r2 > s.cutoff2)
            atomicCAS(s.error, 0, 6);
        const double r = sqrt(p.r2);
        s.j[i * ld + j] = erf((1. / sqrt(a[i].alp2 + a[j].alp2)) * r) / r;
        if (p.r2 <= 1600 && p.r2 >= 1.e-12)
        {
            const double r0 = (a[i].rcov + a[j].rcov) * ATV::units::kAngstromInBohr * 4.0 / 3.0;
            count += 0.5 * (1 + erf((-kCnSteepness / r0) * (r - r0)));
        }
    }
    if (size != s.n - 1)
    {
        // The batched factorizations still run on a failed step. Clear
        // incomplete columns before the unconditional diagonal writes.
        warp::sync();
        for (int k = lane; k < s.n; k += kPairWidth)
            s.j[i * ld + k] = s.jd[i * ld + k] = 0.;
        if (lane == 0)
            atomicCAS(s.error, 0, 6);
        size = 0;
    }
    count = pair_sum(count);
    if (lane != 0)
        return;
    s.counts[i] = size;
    s.partners[i * s.n + size] = i; // On-site AO block only.
    const double cn = fmax(0.0, log(1 + exp(8.0)) - log(1 + exp(8.0 - count)));
    s.cn[i] = cn;
    a[i].dcut = 1 / (1 + exp(count - 8.0));
    const double tmp = a[i].kcn / (sqrt(cn) + 1.e-14);
    a[i].rhs = -a[i].chi + tmp * cn;
    a[i].drhs = 0.5 * tmp;
    s.q[i] = a[i].rhs;
    s.j[i * ld + i] = a[i].diagonal;
    s.j[i * ld + s.n] = s.j[s.n * ld + i] = 1;
    if (i == 0)
    {
        s.q[s.n] = s.charge;
        s.j[s.n * ld + s.n] = 0;
    }
}

// The projector uses eps only between the two EEQ solves.
__global__ void eeq_residual(System s, const PairAtom* a, const double* solution, bool response)
{
    using ATV::path::internal::CompensatedSum;
    using Reduce = cub::BlockReduce<CompensatedSum, 128>;
    __shared__ Reduce::TempStorage temp;
    const int i = blockIdx.x;
    const double rhs = response ? s.h[i] : (i == s.n ? s.charge : a[i].rhs);
    CompensatedSum residual{threadIdx.x == 0 ? rhs : 0., 0.};
    for (int j = threadIdx.x; j <= s.n; j += blockDim.x)
    {
        const double entry = s.eeq[i * (s.n + 1) + j];
        const double product = entry * solution[j];
        residual += -product;
        residual += fma(-entry, solution[j], product);
    }
    const auto sum = Reduce(temp).Sum(residual);
    if (!threadIdx.x)
        s.eps[i] = sum.high;
}

template <bool Grad>
__global__ void pair_energy(System s, PairAtom* a, const int* info)
{
    if (info[0] || info[1])
    {
        if (blockIdx.x == 0 && threadIdx.x == 0)
            atomicCAS(s.error, 0, 2);
        return;
    }
    const int i = blockIdx.x * 4 + threadIdx.x / kPairWidth;
    const int lane = threadIdx.x % kPairWidth;
    if (i >= s.n || *s.error)
        return;
    const auto& u = a[i];
    double energy = 0;
    double dc = 0;
    double g[3] = {};
    for (int index = lane; index < s.counts[i]; index += kPairWidth)
    {
        const int j = s.partners[i * s.n + index];
        const PairDistance p(s, i, j);
        if (p.r2 > 1600 || !(p.r2 > 0))
            continue;
        const auto& v = a[j];
        const double r = sqrt(p.r2);
        double radial = 0;
        if (p.r2 >= 1.e-6)
        {
            const double den = u.en - v.en;
            const double den2 = den * den;
            const double alpha = sqrt(u.alpha * v.alpha) * (1 + (0.01 * den2 + 0.01 * den2 * den2) * kGfn0RepEnScale);
            const double exponent = alpha * pow(p.r2, 0.75);
            const double rep = exp(-exponent) * (u.zeff * v.zeff) / r;
            energy += rep;
            if constexpr (Grad)
                radial -= rep * (1.5 * exponent + 1) / p.r2;
        }
        if (p.r2 <= 200 && basis::srb_pair(u.z, v.z))
        {
            const double ri = u.r0 + u.cnfak * s.cn[i] + kGfn0SrbShift;
            const double rj = v.r0 + v.cnfak * s.cn[j] + kGfn0SrbShift;
            const double ff = basis::srb_scale(u.srb_en, v.srb_en);
            const double dr = r - (ri + rj) * ff;
            const double pre = basis::srb_steepness(u.pauling, v.pauling);
            const double srb = kGfn0SrbPrefactor * exp(-pre * dr * dr);
            energy += srb;
            if constexpr (Grad)
            {
                const double deriv = 2 * pre * dr * srb;
                radial -= deriv / r;
                dc += deriv * ff * u.cnfak;
            }
        }
        if constexpr (Grad)
        {
            for (int k = 0; k < 3; ++k)
                g[k] += radial * p.d[k];
        }
    }
    energy = pair_sum(energy);
    if (lane == 0)
    {
        // Jq = x, hence the stationary EEQ energy is -q^T x / 2,
        // including the Lagrange multiplier for a charged system.
        energy -= s.q[i] * u.rhs;
        if (i == 0)
            energy -= s.q[s.n] * s.charge;
        atomicAdd(s.energy, 0.5 * energy);
    }
    if constexpr (Grad)
    {
        dc = pair_sum(dc);
        if (lane == 0)
            s.dc[i] += dc;
        add_pair_gradient(s, i, g);
    }
}

// With J adj = dE/dq, charge response is adj^T (dx - dJ q).
// The stationary EEQ term independently contributes q^T dJ q / 2 - q^T dx.
__device__ double cn_response(const System& s, const PairAtom* a, int i)
{
    return a[i].dcut * (s.dc[i] + (s.adj[i] - s.q[i]) * a[i].drhs);
}

__global__ void pair_response(System s, PairAtom* a)
{
    const int i = blockIdx.x * 4 + threadIdx.x / kPairWidth;
    const int lane = threadIdx.x % kPairWidth;
    if (i >= s.n || *s.error)
        return;
    const double dc = cn_response(s, a, i);
    double g[3] = {};
    for (int index = lane; index < s.counts[i]; index += kPairWidth)
    {
        const int j = s.partners[i * s.n + index];
        const PairDistance p(s, i, j);
        if (!(p.r2 > 0))
            continue;
        const double r = sqrt(p.r2);
        const double gij2 = 1 / (a[i].alp2 + a[j].alp2);
        const double coulomb = erf(sqrt(gij2 * p.r2)) / r;
        const double dJ = (2 * sqrt(gij2) * exp(-gij2 * p.r2) / kPairSqrtPi - coulomb) / p.r2;
        double radial = (s.q[i] * s.q[j] - s.adj[i] * s.q[j] - s.adj[j] * s.q[i]) * dJ;
        if (p.r2 <= 1600 && p.r2 >= 1.e-12)
        {
            const double r0 = (a[i].rcov + a[j].rcov) * ATV::units::kAngstromInBohr * 4.0 / 3.0;
            const double t = kCnSteepness * (r - r0) / r0;
            const double derf = -kCnSteepness / (kPairSqrtPi * r0) * exp(-t * t);
            radial += (dc + cn_response(s, a, j)) * derf / r;
        }
        for (int k = 0; k < 3; ++k)
            g[k] += radial * p.d[k];
    }
    add_pair_gradient(s, i, g);
}
