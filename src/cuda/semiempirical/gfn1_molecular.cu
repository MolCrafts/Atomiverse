/// @file cuda/semiempirical/gfn1_molecular.cu
/// @brief Molecular GFN1 coordinates, repulsion and dispersion.
#include "atomiverse/core/dispersion/internal/d3_switch.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn1_tables.h"
#include "atomiverse/cpu/semiempirical/basis_data/ipea_tables.h"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/internal/open_positions.cuh"
#include "atomiverse/electronic/internal/gfn1_range.h"
#include "gfn1_rows.cuh"
#include "gfn1_workspace.cuh"

namespace ATV::cuda::semiempirical
{
namespace
{
using namespace gfn1;
using ATV::electronic::internal::kPairRangeBohr;
using ATV::electronic::internal::kShortRangeBohr;
using ATV::electronic::internal::kSwitchWidthBohr;

using namespace ATV::cpu::semiempirical::basis_data;
__global__ void coordinates(System s, Frame f, Box box)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= s.atoms)
        return;
    const auto& a = f.atoms;
    const auto cell = box.current();
    // The FP64 input carries the image flags of the Frame it came from.
    const auto r0 =
        s.input ? cuda::internal::image_offset(cell, a.image, i) : cuda::internal::open_position(a, cell, i);
    Vec r{{r0.x * units::kAngstromInBohr, r0.y * units::kAngstromInBohr, r0.z * units::kAngstromInBohr}};
    if (s.input)
    {
        for (int k = 0; k < 3; ++k)
            r.x[k] += s.input[i].x[k] * s.input_to_bohr;
    }
    if (s.z[i] != a.atomic_number[i] || !isfinite(r.x[0]) || !isfinite(r.x[1]) || !isfinite(r.x[2]))
        atomicCAS(&s.state->error, 0, -1);
    s.xyz[i] = r;
    // The captured SCC graph reads these shifts, even if the field changes
    // between evaluations. Keep the unwrapped input origin for ions.
    double shift = 0;
    for (int k = 0; k < 3; ++k)
        shift += r.x[k] * s.g.field.x[k];
    s.field_shift[i] = shift;
}

__device__ double separation(System s, int i, int j, Vec& d)
{
    double r2 = 0;
    for (int k = 0; k < 3; ++k)
    {
        d.x[k] = s.xyz[i].x[k] - s.xyz[j].x[k];
        r2 += d.x[k] * d.x[k];
    }
    return r2;
}
__device__ double count(double r2, double rc) { return 1. / (1. + exp(-16. * (rc / sqrt(r2) - 1.))); }
__global__ void reference_weights(System s)
{
    int i = blockIdx.x;
    const auto& e = s.table[s.z[i]];
    double cn = 0;
    for (int slot = threadIdx.x; slot < s.atoms; slot += blockDim.x)
    {
        const int j = s.g.partner(i, slot, s.atoms);
        if (j == i)
            continue;
        Vec d;
        double r2 = separation(s, i, j, d);
        if (r2 < 1e-12)
            atomicCAS(&s.state->error, 0, -1);
        if (r2 <= kShortRangeBohr * kShortRangeBohr)
            cn += count(r2, e.radius + s.table[s.z[j]].radius);
    }
    using Sum = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Sum::TempStorage tmp;
    cn = Sum(tmp).Sum(cn);
    if (threadIdx.x)
        return;
    auto& w = s.weights[i];
    double minimum = HUGE_VAL;
    double norm = 0;
    double mean = 0;
    for (int a = 0; a < e.references; ++a)
    {
        double dc = e.cn[a] - cn;
        minimum = fmin(minimum, dc * dc);
    }
    for (int a = 0; a < e.references; ++a)
    {
        double dc = e.cn[a] - cn;
        w.w[a] = exp(-4 * (dc * dc - minimum));
        norm += w.w[a];
    }
    for (int a = 0; a < e.references; ++a)
    {
        w.w[a] /= norm;
        mean += w.w[a] * 8 * (e.cn[a] - cn);
    }
    for (int a = 0; a < e.references; ++a)
        w.dw[a] = w.w[a] * (8 * (e.cn[a] - cn) - mean);
}
template <bool Chain>
__global__ void dispersion(System s)
{
    int i = blockIdx.x;
    const auto& e = s.table[s.z[i]];
    auto& w = s.weights[i];
    using Part = ::cuda::std::array<double, 5>;
    Part term{};
    for (int slot = threadIdx.x; slot < s.atoms; slot += blockDim.x)
    {
        const int j = s.g.partner(i, slot, s.atoms);
        if (i == j)
            continue;
        Vec d;
        double r2 = separation(s, i, j, d);
        const auto& b = s.table[s.z[j]];
        double slope = 0.0;
        if constexpr (Chain)
        {
            if (r2 > kShortRangeBohr * kShortRangeBohr)
                continue;
            double rc = e.radius + b.radius;
            double c = count(r2, rc);
            slope = -(w.dedcn + s.weights[j].dedcn) * c * (1 - c) * 16 * rc / (r2 * sqrt(r2));
        }
        else
        {
            if (r2 > kPairRangeBohr * kPairRangeBohr)
                continue;
            double c6 = 0;
            double dc = 0;
            for (int a = 0; a < e.references; ++a)
            {
                for (int t = 0; t < b.references; ++t)
                {
                    double ref = e.c6[s.z[j]][7 * a + t] * s.weights[j].w[t];
                    c6 += w.w[a] * ref;
                    dc += w.dw[a] * ref;
                }
            }
            double rr = 3 * e.r2r4 * b.r2r4;
            double r0 = s.g.ipea ? kIpeaD3a1 * sqrt(rr) + kIpeaD3a2 : kGfn1D3a1 * sqrt(rr) + kGfn1D3a2;
            const double s6 = s.g.ipea ? kIpeaD3s6 : kGfn1D3s6;
            const double s8 = s.g.ipea ? kIpeaD3s8 : kGfn1D3s8;
            double u = r0 * r0;
            double u6 = u * u * u;
            double r4 = r2 * r2;
            double t6 = 1 / (r4 * r2 + u6);
            double t8 = 1 / (r4 * r4 + u6 * u);
            double energy = s6 * t6 + s8 * rr * t8;
            double derivative = -6 * s6 * r4 * t6 * t6 - 8 * s8 * rr * r4 * r2 * t8 * t8;
            ATV::dispersion::internal::switch_d3_pair(r2, kPairRangeBohr, kSwitchWidthBohr, energy, derivative);
            term[3] -= 0.5 * c6 * energy;
            term[4] -= dc * energy;
            slope = -c6 * derivative;
        }
        for (int k = 0; k < 3; ++k)
            term[k] += slope * d.x[k];
    }
    using Sum = cub::BlockReduce<Part, kDefaultBlock>;
    __shared__ Sum::TempStorage tmp;
    auto total = Sum(tmp).Reduce(term, SumComponents<double, 5>{});
    if (threadIdx.x)
        return;
    if constexpr (Chain)
    {
        for (int k = 0; k < 3; ++k)
            s.grad[i].x[k] += w.gradient.x[k] + total[k];
    }
    else
    {
        w.dedcn = total[4];
        for (int k = 0; k < 3; ++k)
            w.gradient.x[k] = total[k];
        atomicAdd(&s.state->nuclear, total[3] + s.g.repulsion[i]);
    }
}
} // namespace

void internal::Gfn1Workspace::geometry(Frame frame, const Box& box, const PairList& list, cudaStream_t stream) const
{
    coordinates<<<grid_size(s.atoms), kDefaultBlock, 0, stream>>>(s, frame, box);
    internal::molecular_rows(list, s.atoms, s.xyz, s.cutoff, s.rows, &s.state->error, stream);
    s.g.update(s.atoms, s.n, stream);
    reference_weights<<<s.atoms, kDefaultBlock, 0, stream>>>(s);
    dispersion<false><<<s.atoms, kDefaultBlock, 0, stream>>>(s);
}

void internal::Gfn1Workspace::gradient(cudaStream_t stream) const
{
#ifndef ATV_GPU_HIP
    if (projector)
    {
        // H C = S C eps implies W = P H S^-1 for any occupations.
        // For any complete S-orthonormal basis X, S^-1 = X X^T.
        product(h, x, tmp);
        product(p, tmp, orth);
        product(orth, x, w, CUBLAS_OP_N, CUBLAS_OP_T);
    }
    else
#endif
    {
        populations().density(blas, c, s.occ, s.eps, tmp, w, stream);
    }
    // IPEA differentiates the electrostatic energy at the output populations.
    if (s.g.ipea)
    {
        interactions().hamiltonian(s.out, s.g.gamma, s.cubic, s.ao_shell, s.g.overlap, s.g.h0, s.v, h, stream);
    }
    s.g.gradient(s.atoms, s.n, p, w, s.v, s.out, scratch, s.grad, stream);
    dispersion<true><<<s.atoms, kDefaultBlock, 0, stream>>>(s);
}

} // namespace ATV::cuda::semiempirical
