/// @file src/cuda/semiempirical/gfn0_ao.cuh
/// @brief GFN0 extended Hückel matrix assembly and analytic gradient.
/// Included inside the implementation namespace of the GFN0 solver.
#pragma once

namespace basis = ATV::cpu::semiempirical::internal;

struct Orbital
{
    // The longest contraction is hydrogen's orthogonalized 2s (2 + 3).
    static constexpr int capacity = 5;
    int atom, L, ang, valence, count;
    double alp[capacity], cont[capacity];
    double zeta, en, radius, poly;
    double self_e, k_cn, k_q_shell, k_q_atom;

    __device__ double level(const System& s) const
    {
        const double q = s.q[atom];
        return self_e - k_cn * s.cn[atom] - k_q_shell * q - k_q_atom * q * q;
    }

    __device__ void accumulate_response(const System& s, double weight) const
    {
        atomicAdd(s.dc + atom, -weight * k_cn);
        atomicAdd(s.adj + atom, weight * (-k_q_shell - 2.0 * k_q_atom * s.q[atom]));
    }
};

std::vector<Orbital> orbitals(const std::vector<const Gfn0Element*>& elements)
{
    std::vector<basis::AO> aos;
    basis::build_basis(elements, static_cast<int>(elements.size()), aos);
    std::vector<Orbital> result(aos.size());
    for (std::size_t i = 0; i < aos.size(); ++i)
    {
        const auto& a = aos[i];
        const auto& e = *elements[a.atom];
        auto& u = result[i];
        if (a.alp.size() > Orbital::capacity)
            throw std::runtime_error("GFN0: contracted basis exceeds CUDA orbital capacity");
        u.atom = a.atom;
        u.L = a.L;
        u.ang = a.ang;
        u.valence = a.valence;
        u.count = static_cast<int>(a.alp.size());
        for (int k = 0; k < u.count; ++k)
        {
            u.alp[k] = a.alp[k];
            u.cont[k] = a.cont[k];
        }
        u.zeta = a.zeta;
        u.en = e.en_ham;
        u.radius = e.rad_ang * ATV::units::kAngstromInBohr;
        u.poly = e.shell_poly[a.ang];
        u.self_e = e.self_e[a.shell];
        u.k_cn = e.k_cn[a.shell];
        u.k_q_shell = e.k_q_shell[a.shell];
        u.k_q_atom = e.k_q_atom;
    }
    return result;
}

// Four warps per block. Each warp contracts one lower-triangle AO pair.
// Recompute primitive derivatives after the solve so no derivative matrices
// are needed. P includes spin multiplicity and W is already in hartree.
template <bool Grad>
__global__ void ao_pairs(System s, const Orbital* ao)
{
    constexpr int width = warp::kSubgroupSize;
    using Reduce = cub::WarpReduce<double, width>;
    __shared__ typename Reduce::TempStorage scratch[4];
    const int group = threadIdx.x / width;
    const int lane = threadIdx.x % width;
    const int mu = blockIdx.y;
    // On invalid input give the unconditional library calls a benign
    // identity metric. The sticky device fault suppresses publication.
    if (*s.error)
    {
        if constexpr (!Grad)
        {
            const int nu = blockIdx.x * 4 + group;
            if (lane == 0 && nu <= mu)
            {
                s.overlap[mu * s.m + nu] = s.overlap[nu * s.m + mu] = (mu == nu);
                s.h[mu * s.m + nu] = s.h[nu * s.m + mu] = 0;
            }
        }
        return;
    }
    const auto& u = ao[mu];
    const int i = u.atom;
    // Each listed s/p center supplies at most four orbitals, one per
    // warp. The last entry is the on-site block, including its diagonal.
    const int j = s.partners[i * s.n + blockIdx.x];
    const int nu = s.first_ao[j] + group;
    if (nu >= s.first_ao[j + 1] || nu > mu)
        return;
    const auto& v = ao[nu];
    const auto ij = static_cast<std::size_t>(mu) * s.m + nu;
    const auto ji = static_cast<std::size_t>(nu) * s.m + mu;
    if (i == j)
    {
        if (lane == 0)
        {
            if constexpr (Grad)
            {
                if (mu == nu)
                    u.accumulate_response(s, s.p[ij] * kXtbEvInHartree);
            }
            else
            {
                s.overlap[ij] = s.overlap[ji] = mu == nu ? 1.0 : 0.0;
                s.h[ij] = s.h[ji] = mu == nu ? u.level(s) : 0.0;
            }
        }
        return;
    }
    double ri[3];
    double rj[3];
    for (int k = 0; k < 3; ++k)
    {
        ri[k] = s.xyz[k * s.n + i];
        rj[k] = s.xyz[k * s.n + j];
    }
    static_assert(Orbital::capacity * Orbital::capacity <= width);
    double overlap = 0.0;
    double ds[3] = {};
    if (lane < u.count * v.count)
    {
        const int a = lane / v.count;
        const int b = lane % v.count;
        if constexpr (Grad)
        {
            basis::primitive_overlap_grad(u.alp[a], ri, u.L, v.alp[b], rj, v.L, overlap, ds);
        }
        else
        {
            overlap = basis::primitive_overlap(u.alp[a], ri, u.L, v.alp[b], rj, v.L);
        }
        const double weight = u.cont[a] * v.cont[b];
        overlap *= weight;
        if constexpr (Grad)
        {
            for (double& d : ds)
                d *= weight;
        }
    }
    overlap = Reduce(scratch[group]).Sum(overlap);
    if constexpr (Grad)
    {
        for (double& d : ds)
        {
            warp::sync();
            d = Reduce(scratch[group]).Sum(d);
        }
    }
    if (lane != 0)
        return;

    const double km = basis::hamiltonian_scale(u, v, u.en - v.en);
    const double hav = 0.5 * km * (u.level(s) + v.level(s));
    double poly = 0.0;
    double dpoly[3];
    basis::dshell_poly(u.poly, v.poly, u.radius, v.radius, ri, rj, poly, dpoly);
    if constexpr (Grad)
    {
        const double pij = s.p[ij] * kXtbEvInHartree;
        const double pulay = 2.0 * (hav * poly * pij - s.w[ij]);
        // Differentiate the product directly, including at polynomial zeros.
        const double radial = 2.0 * hav * pij * overlap;
        for (int k = 0; k < 3; ++k)
        {
            const double g = pulay * ds[k] + radial * dpoly[k];
            atomicAdd(s.grad + k * s.n + i, g);
            atomicAdd(s.grad + k * s.n + j, -g);
        }
        const double weight = km * poly * pij * overlap;
        u.accumulate_response(s, weight);
        v.accumulate_response(s, weight);
    }
    else
    {
        s.overlap[ij] = s.overlap[ji] = overlap;
        s.h[ij] = s.h[ji] = hav * poly * overlap;
    }
}
