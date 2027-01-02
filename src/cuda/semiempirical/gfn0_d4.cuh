
/// @file cuda/semiempirical/gfn0_d4.cuh
/// @brief Molecular, two-body D4 for GFN0. See cpu/scf/dftd4.cpp for the
/// general formulation. D4 has its own EEQ2019 charges, distinct from GFN0.
#pragma once

namespace d4_data = ATV::cpu::scf::internal;
namespace d4_basis = ATV::cpu::semiempirical::basis_data;

constexpr int kD4Species = d4_basis::kGfn0NElements;
constexpr int kD4Refs = d4_data::kD4MaxRef;
constexpr int kD4States = kD4Species * kD4Refs;

struct D4Table
{
    double c6[kD4States][kD4States];
};

struct D4Atom
{
    int offset, nref;
    double rcov, en, rad2, diag, chi, kcn, r4r2, zeff, hardness;
    int ngw[kD4Refs];
    double cnref[kD4Refs], qref[kD4Refs], maxcn;

    // Per-geometry state. The CN derivative of the EEQ RHS includes its
    // logarithmic cutoff. The D4 CN has no such cutoff.
    double cn, drhs_dcn, dedcn;
    double weight[kD4Refs], dw_dcn[kD4Refs], dw_dq[kD4Refs];
};

// The charge scaling saturates as qmod approaches zero from above.
__host__ __device__ double d4_zeta(double hard, double qref, double qmod, double& derivative)
{
    derivative = 0.0;
    if (qmod <= 0.0)
        return exp(3.0);
    const double e = exp(hard * (1.0 - qref / qmod));
    const double value = exp(3.0 * (1.0 - e));
    if (e != 0.0)
        derivative = -3.0 * hard * qref * e * value / (qmod * qmod);
    return value;
}

// Only the H/C/N/O reference states are needed on the device. Integrate
// their polarizabilities once, before any coordinates enter the calculation.
void setup_d4(std::vector<D4Atom>& atoms, const std::vector<const Gfn0Element*>& elements, D4Table& table)
{
    using namespace d4_data;
    constexpr double freq[kD4NFreq] = {0.000001, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
                                       1.2,      1.4,  1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0};
    double alpha[kD4States][kD4NFreq]{};
    D4Atom species[kD4Species]{};
    for (int t = 0; t < kD4Species; ++t)
    {
        const int z = d4_basis::kGfn0Elements[t].z;
        auto& a = species[t];
        a.offset = t * kD4Refs;
        a.nref = kD4NRef[z];
        a.rcov = kD4Rcov[z];
        a.en = kD4En[z];
        a.rad2 = kD4EeqRad[z] * kD4EeqRad[z];
        a.diag = kD4EeqEta[z] + std::sqrt(2.0 / ATV::units::pi) / kD4EeqRad[z];
        a.chi = kD4EeqChi[z];
        a.kcn = kD4EeqKcn[z];
        a.r4r2 = kD4R4r2[z];
        a.zeff = kD4Zeff[z];
        a.hardness = 2.0 * kD4Hardness[z];
        for (int r = 0; r < a.nref; ++r)
        {
            const int p = d4_idx2(r + 1, z);
            a.cnref[r] = kD4RefCovCn[p];
            a.maxcn = std::max(a.maxcn, a.cnref[r]);
            a.qref[r] = kD4Clsq[p] + a.zeff;
            // Gaussian multiplicity uses the rounded *unweighted* CN.
            const long cn = std::lround(kD4RefCn[p]);
            int count = static_cast<int>(cn == 0);
            for (int j = 1; j <= a.nref; ++j)
                count += static_cast<int>(std::lround(kD4RefCn[d4_idx2(j, z)]) == cn);
            a.ngw[r] = count * (count + 1) / 2;

            const int sys = kD4RefSys[p];
            if (sys == 0)
                continue;
            const double zeff = kD4Zeff[sys];
            double unused = 0.0;
            const double scale = d4_zeta(2.0 * kD4Hardness[sys], zeff, zeff + kD4Clsh[p], unused);
            for (int k = 0; k < kD4NFreq; ++k)
            {
                const double sec = kD4Sscale[sys] * kD4SecAiw[d4_idx_sec(sys, k)] * scale;
                const double raw = kD4Alphaiw[d4_idx_aiw(k, r + 1, z)];
                alpha[a.offset + r][k] = std::max(0.0, kD4Ascale[p] * (raw - kD4Hcount[p] * sec));
            }
        }
    }
    for (int i = 0; i < kD4States; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            double integral = 0.0;
            for (int k = 0; k < kD4NFreq; ++k)
            {
                const double left = k == 0 ? 0.0 : freq[k] - freq[k - 1];
                const double right = k + 1 == kD4NFreq ? 0.0 : freq[k + 1] - freq[k];
                integral += alpha[i][k] * alpha[j][k] * (0.5 * (left + right));
            }
            table.c6[i][j] = table.c6[j][i] = (3.0 / ATV::units::pi) * integral;
        }
    }
    atoms.resize(elements.size());
    for (std::size_t i = 0; i < elements.size(); ++i)
    {
        const auto t = elements[i] - d4_basis::kGfn0Elements;
        atoms[i] = species[t];
    }
}

__device__ double d4_en(double eni, double enj)
{
    const double d = fabs(eni - enj) + 19.08857;
    return 4.10451 * exp(-d * d / (2.0 * 11.28174 * 11.28174));
}

__global__ void d4_setup(System s, D4Atom* a)
{
    const int i = blockIdx.x * 4 + threadIdx.x / kPairWidth;
    const int lane = warp::lane();
    if (i >= s.n)
        return;
    auto& ai = a[i];
    const std::size_t ld = s.n + 1;
    double cn = 0.0;
    double raw = 0.0;
    for (int index = lane; index < s.counts[i]; index += kPairWidth)
    {
        const int j = s.partners[i * s.n + index];
        const auto& aj = a[j];
        const double r2 = PairDistance(s, i, j).r2;
        if (r2 == 0.0 || !isfinite(r2))
        {
            atomicCAS(s.error, 0, 1);
            s.jd[i * ld + j] = 0.0;
            continue;
        }
        const double r = sqrt(r2);
        s.jd[i * ld + j] = erf(sqrt(r2 / (ai.rad2 + aj.rad2))) / r;
        if (r2 > 30.0 * 30.0 || r2 < 1.e-12)
            continue;
        const double rc = ai.rcov + aj.rcov;
        const double c = 0.5 * (1.0 + erf(-kCnSteepness * (r - rc) / rc));
        cn += d4_en(ai.en, aj.en) * c;
        if (r2 <= 25.0 * 25.0)
            raw += c;
    }
    cn = pair_sum(cn);
    raw = pair_sum(raw);
    if (lane != 0)
        return;
    ai.cn = cn;
    const double cut = log(1.0 + exp(8.0)) - log(1.0 + exp(8.0 - raw));
    constexpr double eps = 1.e-14;
    const double root = sqrt(cut + eps);
    ai.drhs_dcn = ai.kcn * (0.5 * cut + eps) / (root * root * root) / (1.0 + exp(raw - 8.0));
    s.qd[i] = -ai.chi + (ai.kcn / root) * cut;
    s.jd[i + i * ld] = ai.diag;
    s.jd[s.n + i * ld] = 1.0;
    s.jd[i + s.n * ld] = 1.0;
    if (i == 0)
    {
        s.jd[s.n + s.n * ld] = 0.0;
        s.qd[s.n] = s.charge;
    }
}

template <bool Grad>
__global__ void d4_weights(System s, D4Atom* a)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.n || *s.error)
        return;
    auto& ai = a[i];
    double norm = 0.0;
    double dnorm = 0.0;
    for (int r = 0; r < ai.nref; ++r)
    {
        const double delta = ai.cn - ai.cnref[r];
        double w = 0.0;
        double dw = 0.0;
        for (int g = 1; g <= ai.ngw[r]; ++g)
        {
            const double gaussian = exp(-6.0 * g * delta * delta);
            w += gaussian;
            if constexpr (Grad)
                dw -= 12.0 * g * delta * gaussian;
        }
        norm += w;
        if constexpr (Grad)
            dnorm += dw;
        ai.weight[r] = w;
        if constexpr (Grad)
            ai.dw_dcn[r] = dw;
    }
    for (int r = 0; r < ai.nref; ++r)
    {
        double w = 0.0;
        double dw = 0.0;
        if (norm > 1.e-150)
        {
            w = ai.weight[r] / norm;
            if constexpr (Grad)
                dw = (ai.dw_dcn[r] - w * dnorm) / norm;
        }
        else
        {
            w = fabs(ai.maxcn - ai.cnref[r]) < 1.e-12 ? 1.0 : 0.0;
            dw = 0.0;
        }
        double dz = 0.0;
        const double z = d4_zeta(ai.hardness, ai.qref[r], s.qd[i] + ai.zeff, dz);
        ai.weight[r] = w * z;
        if constexpr (Grad)
        {
            ai.dw_dcn[r] = dw * z;
            ai.dw_dq[r] = w * dz;
        }
    }
}

// A directed pair contributes half its energy but the entire derivative
// with respect to atom i. The same contraction gives both weight responses.
template <bool Grad>
__global__ void d4_energy(System s, D4Atom* a, const D4Table* table)
{
    const int i = blockIdx.x * 4 + threadIdx.x / kPairWidth;
    const int lane = warp::lane();
    if (i >= s.n || *s.error)
        return;
    const auto& ai = a[i];
    double energy = 0.0;
    double dedcn = 0.0;
    double dedq = 0.0;
    double g[3]{};
    for (int index = lane; index < s.counts[i]; index += kPairWidth)
    {
        const int j = s.partners[i * s.n + index];
        const PairDistance p(s, i, j);
        if (p.r2 > 60.0 * 60.0 || p.r2 < 1.e-24)
            continue;
        const auto& aj = a[j];
        double c6 = 0.0;
        double dc6_dcn = 0.0;
        double dc6_dq = 0.0;
        for (int r = 0; r < ai.nref; ++r)
        {
            double dc6_dw = 0.0;
            for (int t = 0; t < aj.nref; ++t)
                dc6_dw += aj.weight[t] * table->c6[ai.offset + r][aj.offset + t];
            c6 += ai.weight[r] * dc6_dw;
            if constexpr (Grad)
            {
                dc6_dcn += ai.dw_dcn[r] * dc6_dw;
                dc6_dq += ai.dw_dq[r] * dc6_dw;
            }
        }
        const double rr = 3.0 * ai.r4r2 * aj.r4r2;
        const double r0 = d4_basis::kGfn0D4a1 * sqrt(rr) + d4_basis::kGfn0D4a2;
        const double r02 = r0 * r0;
        const double r06 = r02 * r02 * r02;
        const double r6 = p.r2 * p.r2 * p.r2;
        const double r8 = r6 * p.r2;
        const double t6 = 1.0 / (r6 + r06);
        const double t8 = 1.0 / (r8 + r06 * r02);
        const double scale8 = d4_basis::kGfn0D4s8 * rr;
        const double damp = t6 + scale8 * t8;
        energy -= c6 * damp;
        if constexpr (Grad)
        {
            dedcn -= dc6_dcn * damp;
            dedq -= dc6_dq * damp;
            const double pref = c6 * (6.0 * r6 * t6 * t6 + 8.0 * scale8 * r8 * t8 * t8) / p.r2;
            for (int k = 0; k < 3; ++k)
                g[k] += pref * p.d[k];
        }
    }
    energy = pair_sum(energy);
    if (lane == 0)
        atomicAdd(s.energy, 0.5 * energy);
    if constexpr (Grad)
    {
        dedcn = pair_sum(dedcn);
        dedq = pair_sum(dedq);
        if (lane == 0)
        {
            a[i].dedcn = dedcn;
            s.ad[i] = dedq;
        }
        add_pair_gradient(s, i, g);
    }
}

// With J lambda = dE/dq solved, the charge response is
// lambda^T (d(rhs) - dJ q). Only the CN derivatives have finite range.
__global__ void d4_response(System s, D4Atom* a)
{
    const int i = blockIdx.x * 4 + threadIdx.x / kPairWidth;
    const int lane = warp::lane();
    if (i >= s.n || *s.error)
        return;
    const auto& ai = a[i];
    double g[3]{};
    for (int index = lane; index < s.counts[i]; index += kPairWidth)
    {
        const int j = s.partners[i * s.n + index];
        const PairDistance p(s, i, j);
        if (p.r2 < 1.e-24)
            continue;
        const auto& aj = a[j];
        const double r = sqrt(p.r2);
        const double b = 1.0 / sqrt(ai.rad2 + aj.rad2);
        const double br = b * r;
        const double dj = (2.0 / kPairSqrtPi) * b * exp(-br * br) / r - erf(br) / p.r2;
        double dedr = -(s.ad[i] * s.qd[j] + s.ad[j] * s.qd[i]) * dj;
        if (p.r2 <= 30.0 * 30.0 && p.r2 >= 1.e-12)
        {
            const double rc = ai.rcov + aj.rcov;
            const double u = -kCnSteepness * (r - rc) / rc;
            const double dc = -kCnSteepness * exp(-u * u) / (rc * kPairSqrtPi);
            dedr += (ai.dedcn + aj.dedcn) * d4_en(ai.en, aj.en) * dc;
            if (p.r2 <= 25.0 * 25.0)
                dedr += (s.ad[i] * ai.drhs_dcn + s.ad[j] * aj.drhs_dcn) * dc;
        }
        for (int k = 0; k < 3; ++k)
            g[k] += dedr / r * p.d[k];
    }
    add_pair_gradient(s, i, g);
}
