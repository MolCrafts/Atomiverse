/// @file src/cuda/semiempirical/gfn0_pairs.cuh
/// GFN0 pair terms in atomic units. Included inside the solver's private namespace.
#pragma once

struct PairAtom {
    int z;
    double rcov, chi, kcn, alp2, diagonal;
    double en, alpha, zeff;
    double srb_en, r0, cnfak, pauling;
    // Updated once per geometry, before the EEQ solve overwrites its RHS.
    double dcut, rhs, drhs;
};

constexpr double kPairSqrtPi = 1.7724538509055160273;
constexpr double kCnSteepness = 7.5;

void setup_pairs(std::vector<PairAtom>& atoms, const std::vector<int>& Z) {
    atoms.resize(Z.size());
    for (std::size_t i = 0; i < Z.size(); ++i) {
        const auto& e = ATV::cpu::semiempirical::internal::element_row(Z[i]);
        auto& a = atoms[i];
        a.z = e.z;
        a.rcov = e.rcov_d3_ang * ATV::units::kAngstromInBohr * 4.0 / 3.0;
        a.chi = e.eeq_chi;
        a.kcn = e.eeq_kcn;
        a.alp2 = e.eeq_alp * e.eeq_alp;
        a.diagonal =
            2.0 / kPairSqrtPi * (std::sqrt(0.5) / e.eeq_alp) + e.eeq_gam;
        a.en = e.en_ham;
        a.alpha = e.rep_alpha;
        a.zeff = e.zeff;
        a.srb_en = e.srb_en;
        a.r0 = e.srb_r0;
        a.cnfak = e.srb_cnfak;
        // SRB uses Pauling values distinct from the Hamiltonian EN.
        a.pauling = ATV::cpu::semiempirical::internal::pauling_en(a.z);
    }
}

// One warp owns atom i and visits its neighbours in tiles of 32. Directed
// pairs permit coalesced J(:,i) stores and a single writer for each gradient.
constexpr int kPairWidth = warp::kSubgroupSize;
using PairReduce = cub::WarpReduce<double, kPairWidth>;

__device__ double pair_sum(double v) {
    __shared__ PairReduce::TempStorage storage[4];
    const double sum = PairReduce(storage[threadIdx.x / kPairWidth]).Sum(v);
    warp::sync(); // The same temporary storage is reused for each component.
    return sum;
}

__device__ void add_pair_gradient(const System& s, int i, const double* g) {
    for (int k = 0; k < 3; ++k) {
        const double total = pair_sum(g[k]);
        if (threadIdx.x % kPairWidth == 0)
            s.grad[k * s.n + i] += total;
    }
}

struct PairDistance {
    double d[3], r2;
    __device__ PairDistance(const System& s, int i, int j) : r2(0) {
        for (int k = 0; k < 3; ++k) {
            d[k] = s.xyz[k * s.n + i] - s.xyz[k * s.n + j];
            r2 += d[k] * d[k];
        }
    }
};

__global__ void pair_setup(System s, PairAtom* a) {
    const int i = blockIdx.x * 4 + threadIdx.x / kPairWidth;
    const int lane = threadIdx.x % kPairWidth;
    if (i >= s.n)
        return;
    const std::size_t ld = s.n + 1;
    double count = 0;
    for (int j = lane; j < s.n; j += kPairWidth) {
        if (i == j)
            continue;
        const PairDistance p(s, i, j);
        if (p.r2 == 0 || !isfinite(p.r2)) {
            atomicCAS(s.error, 0, 1);
            s.j[i * ld + j] = 0;
            continue;
        }
        const double r = sqrt(p.r2);
        s.j[i * ld + j] = erf(r / sqrt(a[i].alp2 + a[j].alp2)) / r;
        if (p.r2 <= 1600 && p.r2 >= 1.e-12) {
            const double r0 = a[i].rcov + a[j].rcov;
            count += 0.5 * (1 + erf(-kCnSteepness * (r - r0) / r0));
        }
    }
    count = pair_sum(count);
    if (lane != 0)
        return;
    const double cn = fmax(0.0, log(1 + exp(8.0)) - log(1 + exp(8.0 - count)));
    s.cn[i] = cn;
    a[i].dcut = 1 / (1 + exp(count - 8.0));
    const double tmp = a[i].kcn / (sqrt(cn) + 1.e-14);
    a[i].rhs = -a[i].chi + tmp * cn;
    a[i].drhs = 0.5 * tmp;
    s.q[i] = a[i].rhs;
    s.j[i * ld + i] = a[i].diagonal;
    s.j[i * ld + s.n] = s.j[s.n * ld + i] = 1;
    if (i == 0) {
        s.q[s.n] = s.charge;
        s.j[s.n * ld + s.n] = 0;
    }
}

template <bool Grad>
__global__ void pair_energy(System s, PairAtom* a) {
    const int i = blockIdx.x * 4 + threadIdx.x / kPairWidth;
    const int lane = threadIdx.x % kPairWidth;
    if (i >= s.n || *s.error)
        return;
    const auto& u = a[i];
    double energy = 0, dc = 0, g[3] = {};
    for (int j = lane; j < s.n; j += kPairWidth) {
        if (i == j)
            continue;
        const PairDistance p(s, i, j);
        if (p.r2 > 1600 || !(p.r2 > 0))
            continue;
        const auto& v = a[j];
        const double r = sqrt(p.r2);
        double radial = 0;
        if (p.r2 >= 1.e-6) {
            const double den = u.en - v.en;
            const double den2 = den * den;
            const double alpha =
                sqrt(u.alpha * v.alpha)
                * (1 + (0.01 * den2 + 0.01 * den2 * den2) * kGfn0RepEnScale);
            const double exponent = alpha * pow(p.r2, 0.75);
            const double rep = exp(-exponent) * (u.zeff * v.zeff) / r;
            energy += rep;
            if constexpr (Grad)
                radial -= rep * (1.5 * exponent + 1) / p.r2;
        }
        // Only unlike second-period atoms contribute to SRB, so both
        // entries in the CPU srb_row lookup are row 1.
        if (p.r2 <= 200 && u.z != 1 && v.z != 1 && u.z != v.z) {
            const double ri = u.r0 + u.cnfak * s.cn[i] + kGfn0SrbShift;
            const double rj = v.r0 + v.cnfak * s.cn[j] + kGfn0SrbShift;
            const double den = fabs(u.srb_en - v.srb_en);
            const double ff =
                1 - 0.01 * (-1.70549806) * den - 0.01 * 2.10878369 * den * den;
            const double dr = r - (ri + rj) * ff;
            const double en = u.pauling - v.pauling;
            const double pre =
                kGfn0SrbSteepness * (1 + kGfn0SrbEnScale * en * en);
            const double srb = kGfn0SrbPrefactor * exp(-pre * dr * dr);
            energy += srb;
            if constexpr (Grad) {
                const double deriv = 2 * pre * dr * srb;
                radial -= deriv / r;
                dc += deriv * ff * u.cnfak;
            }
        }
        if constexpr (Grad)
            for (int k = 0; k < 3; ++k)
                g[k] += radial * p.d[k];
    }
    energy = pair_sum(energy);
    if (lane == 0) {
        // Jq = x, hence the stationary EEQ energy is -q^T x / 2,
        // including the Lagrange multiplier for a charged system.
        energy -= s.q[i] * u.rhs;
        if (i == 0)
            energy -= s.q[s.n] * s.charge;
        atomicAdd(s.energy, 0.5 * energy);
    }
    if constexpr (Grad) {
        dc = pair_sum(dc);
        if (lane == 0)
            s.dc[i] += dc;
        add_pair_gradient(s, i, g);
    }
}

// With J adj = dE/dq, charge response is adj^T (dx - dJ q).
// The stationary EEQ term independently contributes q^T dJ q / 2 - q^T dx.
__device__ double cn_response(const System& s, const PairAtom* a, int i) {
    return a[i].dcut * (s.dc[i] + (s.adj[i] - s.q[i]) * a[i].drhs);
}

__global__ void pair_response(System s, PairAtom* a) {
    const int i = blockIdx.x * 4 + threadIdx.x / kPairWidth;
    const int lane = threadIdx.x % kPairWidth;
    if (i >= s.n || *s.error)
        return;
    const double dc = cn_response(s, a, i);
    double g[3] = {};
    for (int j = lane; j < s.n; j += kPairWidth) {
        if (i == j)
            continue;
        const PairDistance p(s, i, j);
        if (!(p.r2 > 0))
            continue;
        const double r = sqrt(p.r2);
        const double gij2 = 1 / (a[i].alp2 + a[j].alp2);
        const double coulomb = erf(sqrt(gij2 * p.r2)) / r;
        const double dJ =
            (2 * sqrt(gij2) * exp(-gij2 * p.r2) / kPairSqrtPi - coulomb) / p.r2;
        double radial =
            (s.q[i] * s.q[j] - s.adj[i] * s.q[j] - s.adj[j] * s.q[i]) * dJ;
        if (p.r2 <= 1600 && p.r2 >= 1.e-12) {
            const double r0 = a[i].rcov + a[j].rcov;
            const double t = kCnSteepness * (r - r0) / r0;
            const double derf =
                -kCnSteepness / (kPairSqrtPi * r0) * exp(-t * t);
            radial += (dc + cn_response(s, a, j)) * derf / r;
        }
        for (int k = 0; k < 3; ++k)
            g[k] += radial * p.d[k];
    }
    add_pair_gradient(s, i, g);
}
