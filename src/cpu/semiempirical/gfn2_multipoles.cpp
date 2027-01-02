/// @file src/cpu/semiempirical/gfn2_multipoles.cpp
/// @brief GFN2-xTB atomic and molecular moments, anisotropic electrostatics and field coupling.
#include "gfn2_common.h"
#include "gfn2_evaluation.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace ATV::cpu::semiempirical
{
using basis_data::kGfn2AesDmp3;
using basis_data::kGfn2AesDmp5;
using internal::gfn2::damp;
using internal::gfn2::dot3;
using internal::gfn2::origin_shift_quad;
using internal::gfn2::rthr;
using internal::gfn2::thv;

/// Anisotropic electrostatics (AES) and anisotropic XC (AXC) of
/// GFN2-xTB (Bannwarth, Ehlert, Grimme, JCTC 15, 1652 (2019)).
///
/// Cumulative atomic multipoles of the density P (Mulliken split; the
/// operator is centred on the bra atom A of κ):
///   q_A = −Σ_{l∈A} Δn_l,   Δn_l = Σ_{κ∈l} (PS)_κκ − n⁰_l
///   μ_A = −Σ_{κ∈A} Σ_ν P_κν ⟨κ|r − R_A|ν⟩
///   Θ_A = −Σ_{κ∈A} Σ_ν P_κν ⟨κ|3/2 (r−R_A)⊗(r−R_A) − ½|r−R_A|²|ν⟩
/// Pair energy, R = R_A − R_B, g_n = f_n(R)/R^n:
///   E_AB = g3 (q_A μ_B − q_B μ_A)·R
///        + g5 [q_A R·Θ_B·R + q_B R·Θ_A·R + (μ_A·μ_B) R² − 3(μ_A·R)(μ_B·R)]
///   f_n = 1 / (1 + 6 (R0_AB/R)^{a_n}),  R0_AB = ½ (R0_A + R0_B),
///   R0_A = R_A^mp + (R_max − R_A^mp) / (1 + exp(−k (CN_A − N_A^v − Δ)))
/// AXC: Σ_A f^μ_A |μ_A|² + f^Θ_A Θ_A:Θ_A.
/// Θ is stored packed (xx, xy, yy, xz, yz, zz); derivatives with
/// respect to the packed components carry the factor 2 of the
/// symmetric off-diagonal pair.
double GFN2::Evaluation::aes_eval(const Moments& q)
{
    vq.assign(nat, 0.0);
    vmu.assign(nat, std::array<double, 3>{0, 0, 0});
    vth.assign(nat, std::array<double, 6>{0, 0, 0, 0, 0, 0});
    double e = 0;
    for (int a = 0; a < n_at; ++a)
    {
        const auto& ea = *el[U(a)];
        const auto& mu = q.mu[U(a)];
        const auto& t = q.th[U(a)];
        e += ea.dkernel * dot3(mu.data(), mu.data());
        e += ea.qkernel *
             (t[0] * t[0] + 2.0 * t[1] * t[1] + t[2] * t[2] + 2.0 * t[3] * t[3] + 2.0 * t[4] * t[4] + t[5] * t[5]);
        for (int k = 0; k < 3; ++k)
            vmu[U(a)][U(k)] += 2.0 * ea.dkernel * mu[U(k)];
        const double tq[6] = {2.0, 4.0, 2.0, 4.0, 4.0, 2.0};
        for (int k = 0; k < 6; ++k)
            vth[U(a)][U(k)] += tq[k] * ea.qkernel * t[U(k)];
    }
    if (lattice)
        return e + periodic_aes(q);
    for (int a = 0; a < n_at; ++a)
    {
        for (int b = 0; b < a; ++b)
        {
            const double R[3] = {xyz[U(a)][0] - xyz[U(b)][0], xyz[U(a)][1] - xyz[U(b)][1], xyz[U(a)][2] - xyz[U(b)][2]};
            const double r2 = dot3(R, R);
            const double r = std::sqrt(r2);
            const double rr0 = 0.5 * (r0[U(a)] + r0[U(b)]);
            double f3 = 0;
            double f5 = 0;
            double d1 = 0;
            double d2 = 0;
            damp(r, rr0, kGfn2AesDmp3, f3, d1, d2);
            damp(r, rr0, kGfn2AesDmp5, f5, d1, d2);
            const double g3 = f3 / (r2 * r);
            const double g5 = f5 / (r2 * r2 * r);
            const auto& ma = q.mu[U(a)];
            const auto& mb = q.mu[U(b)];
            const double qa = q.q[U(a)];
            const double qb = q.q[U(b)];
            const double mar = dot3(ma.data(), R);
            const double mbr = dot3(mb.data(), R);
            const double ta = rthr(q.th[U(a)], R);
            const double tb = rthr(q.th[U(b)], R);
            const double mab = dot3(ma.data(), mb.data());
            e += g3 * (qa * mbr - qb * mar) + g5 * ((qa * tb + qb * ta) + (mab * r2 - 3.0 * mar * mbr));
            vq[U(a)] += g3 * mbr + g5 * tb;
            vq[U(b)] += -g3 * mar + g5 * ta;
            for (int k = 0; k < 3; ++k)
            {
                vmu[U(a)][U(k)] += -g3 * qb * R[k] + g5 * (mb[U(k)] * r2 - 3.0 * R[k] * mbr);
                vmu[U(b)][U(k)] += g3 * qa * R[k] + g5 * (ma[U(k)] * r2 - 3.0 * R[k] * mar);
            }
            const double rr[6] = {R[0] * R[0],       2.0 * R[0] * R[1], R[1] * R[1],
                                  2.0 * R[0] * R[2], 2.0 * R[1] * R[2], R[2] * R[2]};
            for (int k = 0; k < 6; ++k)
            {
                vth[U(a)][U(k)] += g5 * qb * rr[k];
                vth[U(b)][U(k)] += g5 * qa * rr[k];
            }
        }
    }
    return e;
}

void GFN2::Evaluation::moments_of_density()
{
    auto spin = std::span(m.packed_).last(spin_shift.size());
    std::ranges::fill(spin, 0.);
    dn.assign(U(n_sh), 0.0);
    mom.q.assign(nat, 0.0);
    mom.mu.assign(nat, std::array<double, 3>{0, 0, 0});
    mom.th.assign(nat, std::array<double, 6>{0, 0, 0, 0, 0, 0});
    for (int mu = 0; mu < n_ao; ++mu)
    {
        const int a = ao_atom[U(mu)];
        double pop = 0;
        const Shell& shell = shells[U(ao_shell[U(mu)])];
        for (int nu = shell.partner_begin; nu < shell.partner_end; ++nu)
        {
            const double p = P(mu, nu);
            pop += p * S(mu, nu);
            for (int k = 0; k < 3; ++k)
                mom.mu[U(a)][U(k)] -= p * dip[pair_index(mu, nu)][U(k)];
            for (int k = 0; k < 6; ++k)
                mom.th[U(a)][U(k)] -= p * quad[pair_index(mu, nu)][U(k)];
        }
        dn[U(ao_shell[U(mu)])] += pop;
        if (polarized())
        {
            double magnetization = 0.;
            for (int nu = shell.partner_begin; nu < shell.partner_end; ++nu)
                magnetization += difference(mu, nu) * S(mu, nu);
            spin[U(ao_shell[U(mu)])] += magnetization;
        }
    }
    for (int ish = 0; ish < n_sh; ++ish)
    {
        dn[U(ish)] -= n0sh[U(ish)];
        mom.q[U(shells[U(ish)].atom)] -= dn[U(ish)];
    }
}

void GFN2::Evaluation::molecular_moments() const
{
    m.molecular_dipole_.fill(0.);
    m.molecular_quadrupole_.fill(0.);
    for (std::size_t a = 0; a < nat; ++a)
    {
        const auto& r = xyz[a];
        const auto& mu = mom.mu[a];
        for (std::size_t k = 0; k < r.size(); ++k)
            m.molecular_dipole_[k] += mom.q[a] * r[k] + mu[k];

        // From the atomic centre, the input origin lies at -R. Project only
        // q RR + R mu + mu R, since the local tensor is already traceless.
        constexpr double zero[6]{};
        const Grad3 origin{-r[0], -r[1], -r[2]};
        double shift[6];
        origin_shift_quad(zero, mu.data(), origin.data(), mom.q[a], shift);
        for (std::size_t k = 0; k < mom.th[a].size(); ++k)
            m.molecular_quadrupole_[k] += mom.th[a][k] + shift[k];
    }
    // Translate the converged moments back to the input origin once.
    // The net charge is exact even when the sum of SCC charges has roundoff.
    const Grad3 opposite{-origin_bohr[0], -origin_bohr[1], -origin_bohr[2]};
    constexpr double zero[6]{};
    double correction[6];
    origin_shift_quad(zero, m.molecular_dipole_.data(), opposite.data(), m.charge_, correction);
    for (std::size_t k = 0; k < m.molecular_quadrupole_.size(); ++k)
        m.molecular_quadrupole_[k] += correction[k];
    for (std::size_t k = 0; k < m.molecular_dipole_.size(); ++k)
        m.molecular_dipole_[k] += m.charge_ * origin_bohr[k];
}

/// Add the derivatives of −F·Σ(q_A R_A + μ_A) to the freshly computed
/// multipole potentials. The centered dipoles and overlap in build_fock
/// then give +F·⟨i|r|j⟩ without another integral matrix.
double GFN2::Evaluation::add_field(const Moments& q)
{
    const auto& field = m.electric_field_;
    if (field == std::array<double, 3>{})
        return 0.0;

    double e = 0;
    for (std::size_t a = 0; a < nat; ++a)
    {
        const double projection = dot3(field.data(), xyz[a].data());
        vq[a] -= projection;
        for (std::size_t k = 0; k < field.size(); ++k)
            vmu[a][k] -= field[k];
        e -= q.q[a] * projection + dot3(field.data(), q.mu[a].data());
    }
    return e;
}

/// Geometry dependence of the multipole energy at frozen multipoles.
void GFN2::Evaluation::add_multipole_gradient()
{
    for (int a = 0; a < n_at; ++a)
    {
        for (int b = 0; b < a; ++b)
        {
            const double R[3] = {xyz[U(a)][0] - xyz[U(b)][0], xyz[U(a)][1] - xyz[U(b)][1], xyz[U(a)][2] - xyz[U(b)][2]};
            const double r2 = dot3(R, R);
            const double r = std::sqrt(r2);
            const double rr0 = 0.5 * (r0[U(a)] + r0[U(b)]);
            double f3 = 0;
            double df3 = 0;
            double df3r0 = 0;
            double f5 = 0;
            double df5 = 0;
            double df5r0 = 0;
            damp(r, rr0, kGfn2AesDmp3, f3, df3, df3r0);
            damp(r, rr0, kGfn2AesDmp5, f5, df5, df5r0);
            const double r3 = r2 * r;
            const double r5 = r3 * r2;
            const double g3 = f3 / r3;
            const double g5 = f5 / r5;
            const double dg3 = (df3 - 3.0 * f3 / r) / r3; // ∂g3/∂R
            const double dg5 = (df5 - 5.0 * f5 / r) / r5;
            const auto& ma = mom.mu[U(a)];
            const auto& mb = mom.mu[U(b)];
            const double qa = mom.q[U(a)];
            const double qb = mom.q[U(b)];
            double w[3];
            for (int k = 0; k < 3; ++k)
                w[k] = qa * mb[U(k)] - qb * ma[U(k)];
            const double e3p = dot3(w, R);
            double ta[3];
            double tb[3];
            thv(mom.th[U(a)], R, ta);
            thv(mom.th[U(b)], R, tb);
            const double mar = dot3(ma.data(), R);
            const double mbr = dot3(mb.data(), R);
            const double mab = dot3(ma.data(), mb.data());
            const double e5p = (qa * dot3(tb, R) + qb * dot3(ta, R)) + (mab * r2 - 3.0 * mar * mbr);
            for (int k = 0; k < 3; ++k)
            {
                const double gk = e3p * dg3 * R[k] / r + g3 * w[k] + e5p * dg5 * R[k] / r +
                                  g5 * (2.0 * (qa * tb[k] + qb * ta[k]) +
                                        (2.0 * mab * R[k] - 3.0 * ma[U(k)] * mbr - 3.0 * mb[U(k)] * mar));
                g[U(a)][U(k)] += gk;
                g[U(b)][U(k)] -= gk;
            }
            const double dEdr0 = 0.5 * (e3p * df3r0 / r3 + e5p * df5r0 / r5);
            dEdcn[U(a)] += dEdr0 * dr0dcn[U(a)];
            dEdcn[U(b)] += dEdr0 * dr0dcn[U(b)];
        }
    }
}
} // namespace ATV::cpu::semiempirical
