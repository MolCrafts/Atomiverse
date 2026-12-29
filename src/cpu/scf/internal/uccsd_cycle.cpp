/// @brief Canonical UHF CCSD. Gauss & Stanton, JCP 103, 3561 (1995), Table III.
/// Increments are packed without redundant amplitudes.
#include "atomiverse/cpu/scf/internal/uccsd_cycle.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/fitted_mo.h"
#include "atomiverse/cpu/scf/internal/spin_orbital_eri.h"
#include <algorithm>
#include <cblas.h>
#include <cmath>
#include <numeric>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf::internal
{
namespace
{
/// @brief Antisymmetrized MO integrals over spin orbitals in the order occupied [α|β], virtual [α|β].
///
/// The spin pairs are read directly, so the antisymmetrization is inline rather than the single-tensor
/// antisym_eri.
class SpinOrbitalIntegrals
{
  public:
    template <typename Coefficients>
    SpinOrbitalIntegrals(const xt::xtensor<double, 4>& eri, const Coefficients& Ca, const Coefficients& Cb, int na,
                         int nb)
        : eri_aa_(ao2mo_full(eri, Ca, static_cast<int>(Ca.shape(1)))),
          eri_bb_(ao2mo_full(eri, Cb, static_cast<int>(Cb.shape(1)))), eri_ab_(ao2mo_block(eri, Ca, Ca, Cb, Cb))
    {
        const int n_mo = static_cast<int>(Ca.shape(1));
        const int no = na + nb;
        const int nva = n_mo - na;
        const int nvb = n_mo - nb;
        so_.resize(static_cast<std::size_t>(no) + nva + nvb);
        for (int i = 0; i < na; ++i)
            so_[i] = SpinOrbital{i, 0};
        for (int i = 0; i < nb; ++i)
            so_[na + i] = SpinOrbital{i, 1};
        for (int a = 0; a < nva; ++a)
            so_[no + a] = SpinOrbital{na + a, 0};
        for (int a = 0; a < nvb; ++a)
            so_[no + nva + a] = SpinOrbital{nb + a, 1};
    }
    [[nodiscard]] const SpinOrbital& orbital(int p) const { return so_[p]; }
    /// @brief ⟨pq||rs⟩ = (pr|qs) − (ps|qr)
    double operator()(int p, int q, int r, int s) const
    {
        const SpinOrbital& P = so_[p];
        const SpinOrbital& Q = so_[q];
        const SpinOrbital& R = so_[r];
        const SpinOrbital& S = so_[s];
        double v = 0.0;
        if (P.spin == R.spin && Q.spin == S.spin)
            v += chemist(P, R, Q, S); // (pr|qs)
        if (P.spin == S.spin && Q.spin == R.spin)
            v -= chemist(P, S, Q, R); // (ps|qr)
        return v;
    }

  private:
    [[nodiscard]] double chemist(const SpinOrbital& p, const SpinOrbital& q, const SpinOrbital& r,
                                 const SpinOrbital& s) const
    {
        // (pq|rs) with p,q same spin and r,s same spin.
        if (p.spin != q.spin || r.spin != s.spin)
            return 0.0;
        if (p.spin == 0 && r.spin == 0)
            return eri_aa_(p.spat, q.spat, r.spat, s.spat);
        if (p.spin == 0 && r.spin == 1)
            return eri_ab_(p.spat, q.spat, r.spat, s.spat);
        if (p.spin == 1 && r.spin == 0)
            return eri_ab_(r.spat, s.spat, p.spat, q.spat);
        return eri_bb_(p.spat, q.spat, r.spat, s.spat);
    }
    // Chemist MO ERIs for spin pairs: eri_στ(p,q,r,s) = (p_σ q_σ | r_τ s_τ).
    // ⟨pq‖rs⟩ needs (pr|qs) = eri_στ(p,r,q,s) when p,r ∈ σ and q,s ∈ τ.
    xt::xtensor<double, 4> eri_aa_, eri_bb_, eri_ab_;
    std::vector<SpinOrbital> so_;
};

/// Fill only blocks with occupied indices. The fitted route never constructs a virtual quartet.
template <class Integrals>
void occupied_blocks(const Integrals& g, CCSDSolution& solution)
{
    const int no = solution.no;
    const int nv = solution.nv;
    const auto No = static_cast<std::size_t>(no);
    const auto Nv = static_cast<std::size_t>(nv);
    auto& oooo = solution.oooo;
    oooo = xt::zeros<double>({No, No, No, No});
    auto& ooov = solution.ooov;
    ooov = xt::zeros<double>({No, No, No, Nv});
    auto& oovv = solution.oovv;
    oovv = xt::zeros<double>({No, No, Nv, Nv});
    auto& ovov = solution.ovov;
    ovov = xt::zeros<double>({No, Nv, No, Nv});
    auto& ovvv = solution.ovvv;
    ovvv = xt::zeros<double>({No, Nv, Nv, Nv});

    for (int p = 0; p < no; ++p)
    {
        for (int q = 0; q < no; ++q)
        {
            for (int r = 0; r < no; ++r)
            {
                for (int s = 0; s < no; ++s)
                    oooo(p, q, r, s) = g(p, q, r, s);
                for (int s = 0; s < nv; ++s)
                    ooov(p, q, r, s) = g(p, q, r, no + s);
            }
            for (int r = 0; r < nv; ++r)
            {
                for (int s = 0; s < nv; ++s)
                    oovv(p, q, r, s) = g(p, q, no + r, no + s);
            }
        }
    }
    for (int p = 0; p < no; ++p)
    {
        for (int q = 0; q < nv; ++q)
        {
            for (int r = 0; r < no; ++r)
            {
                for (int s = 0; s < nv; ++s)
                    ovov(p, q, r, s) = g(p, no + q, r, no + s);
            }
            for (int r = 0; r < nv; ++r)
            {
                for (int s = 0; s < nv; ++s)
                    ovvv(p, q, r, s) = g(p, no + q, no + r, no + s);
            }
        }
    }
}

void virtual_block(const SpinOrbitalIntegrals& g, CCSDSolution& solution)
{
    const int no = solution.no;
    const int nv = solution.nv;
    const auto Nv = static_cast<std::size_t>(nv);
    auto& vvvv = solution.vvvv;
    vvvv.resize({Nv, Nv, Nv, Nv});
    for (int p = 0; p < nv; ++p)
    {
        for (int q = 0; q < nv; ++q)
        {
            for (int r = 0; r < nv; ++r)
            {
                for (int s = 0; s < nv; ++s)
                    vvvv(p, q, r, s) = g(no + p, no + q, no + r, no + s);
            }
        }
    }
}

/// @brief Physical Fock matrix of the accepted density.
/// @param ha Bare Hamiltonian in the alpha orbitals [Ha], `hb` in the beta ones.
template <class Integrals>
void build_fock(const Integrals& g, const xt::xtensor<double, 2>& ha, const xt::xtensor<double, 2>& hb,
                CCSDSolution& solution)
{
    const int no = solution.no;
    const int nv = solution.nv;
    const auto No = static_cast<std::size_t>(no);
    const auto Nv = static_cast<std::size_t>(nv);
    auto fock = [&](int p, int q) {
        const auto& P = g.orbital(p);
        const auto& Q = g.orbital(q);
        if (P.spin != Q.spin)
            return 0.;
        double value = (P.spin ? hb : ha)(P.spat, Q.spat);
        for (int i = 0; i < no; ++i)
            value += g(p, i, q, i);
        return value;
    };
    solution.eps_so.resize(no + nv);
    solution.foo.resize({No, No});
    solution.fvv.resize({Nv, Nv});
    solution.fov.resize({No, Nv});
    for (int i = 0; i < no; ++i)
    {
        for (int j = 0; j < no; ++j)
            solution.foo(i, j) = fock(i, j);
        for (int a = 0; a < nv; ++a)
            solution.fov(i, a) = fock(i, no + a);
        solution.eps_so[i] = solution.foo(i, i);
    }
    for (int a = 0; a < nv; ++a)
    {
        for (int b = 0; b < nv; ++b)
            solution.fvv(a, b) = fock(no + a, no + b);
        solution.eps_so[no + a] = solution.fvv(a, a);
    }
}

/// @brief Every independent single and double that conserves the spin, with its denominator.
std::vector<UccsdCycle::Excitation> spin_conserving_excitations(const CCSDSolution& s)
{
    const int no = s.no;
    const int na = s.n_alpha;
    const int nb = s.n_beta;
    const int nva = s.n_vir_a;
    const int nvb = s.n_vir_b;
    std::vector<UccsdCycle::Excitation> list;
    auto gap = [&](int i, int a) {
        const double d = s.eps_so[i] - s.eps_so[no + a];
        if (!std::isfinite(d) || d >= 0)
            throw std::invalid_argument("UCCSD: invalid spin-conserving denominator");
        return d;
    };
    for (int spin = 0; spin < 2; ++spin)
    {
        int oi = spin ? na : 0;
        int oe = spin ? na + nb : na;
        int vi = spin ? nva : 0;
        int ve = spin ? nva + nvb : nva;
        for (int i = oi; i < oe; ++i)
        {
            for (int a = vi; a < ve; ++a)
                list.push_back({i, -1, a, -1, gap(i, a)});
        }
        for (int i = oi; i < oe; ++i)
        {
            for (int j = oi; j < i; ++j)
            {
                for (int a = vi; a < ve; ++a)
                {
                    for (int b = vi; b < a; ++b)
                        list.push_back({i, j, a, b, gap(i, a) + gap(j, b)});
                }
            }
        }
    }
    for (int i = 0; i < na; ++i)
    {
        for (int j = na; j < na + nb; ++j)
        {
            for (int a = 0; a < nva; ++a)
            {
                for (int b = nva; b < nva + nvb; ++b)
                    list.push_back({i, j, a, b, gap(i, a) + gap(j, b)});
            }
        }
    }
    return list;
}
} // namespace

UccsdCycle::UccsdCycle(const IntegralView& ints, const SlaterDeterminant& det, double reference, int diis_history,
                       const RealMatrix* fit)
    : e_scf(reference), history(std::max(diis_history, 1))
{
    using Spin = SlaterDeterminant::Spin;
    if (!fit && ints.ERI.size() == 0)
    {
        throw std::invalid_argument("UCCSD: ERI is not materialized; need compute_eri=true.");
    }
    if (det.restricted())
    {
        throw std::invalid_argument("UCCSD: requires an unrestricted (UHF) determinant — use "
                                    "CCSD with an RHF reference for a closed shell.");
    }
    if (det.generalized())
    {
        throw std::invalid_argument("UCCSD: GHF (spinor) reference is not supported.");
    }
    const auto& Ca = det.coefficients(Spin::alpha);
    const auto& Cb = det.coefficients(Spin::beta);
    const xt::xtensor<double, 1>& eps_a = det.orbital_energies(Spin::alpha);
    const xt::xtensor<double, 1>& eps_b = det.orbital_energies(Spin::beta);
    const int n_mo = static_cast<int>(Ca.shape(1));
    if (static_cast<int>(Cb.shape(1)) != n_mo)
    {
        throw std::invalid_argument("UCCSD: α and β MO counts differ — unsupported.");
    }
    const int na = det.n_electrons(Spin::alpha);
    const int nb = det.n_electrons(Spin::beta);
    const int nva = n_mo - na;
    const int nvb = n_mo - nb;
    if (nva < 0 || nvb < 0)
    {
        throw std::invalid_argument("UCCSD: occupation exceeds MO count.");
    }

    auto finite = [](const auto& values) {
        return std::all_of(values.begin(), values.end(), [](double x) { return std::isfinite(x); });
    };
    if (!std::isfinite(reference) || !finite(eps_a) || !finite(eps_b) || !finite(Ca) || !finite(Cb) ||
        !(fit ? finite(*fit) : finite(ints.ERI)) || !finite(ints.Hcore))
        throw std::invalid_argument("UCCSD: nonfinite reference");
    solution.n_alpha = solution.n_occ_sp = na;
    solution.n_beta = nb;
    solution.n_vir_a = solution.n_vir_sp = nva;
    solution.n_vir_b = nvb;
    solution.no = na + nb;
    solution.nv = nva + nvb;
    for (auto spin : {Spin::alpha, Spin::beta})
    {
        for (int i = 0; i < n_mo; ++i)
        {
            if (det.occupations(spin)(i) != (i < det.n_electrons(spin) ? 1. : 0.))
                throw std::invalid_argument("UCCSD: expected integer occupied-first orbitals");
        }
    }
    // A fully polarized determinant can still have spin-flip excitations.
    // EOM needs its Fock and ERI blocks even when T1 and T2 vanish.
    trivial = (na == 0 || nva == 0) && (nb == 0 || nvb == 0);
    if (solution.no == 0 || solution.nv == 0)
    {
        return;
    }
    const int no = na + nb;
    const int nv = nva + nvb;
    const auto No = static_cast<std::size_t>(no);
    const auto Nv = static_cast<std::size_t>(nv);

    // Use the physical Fock at the accepted density. A converged DIIS
    // extrapolate can have different eigenvalues even for the identical
    // occupied projector.
    const auto ha = mo_hcore(ints.Hcore, Ca, n_mo);
    const auto hb = mo_hcore(ints.Hcore, Cb, n_mo);
    if (fit)
    {
        std::array<RealMatrix, 2> factors;
        for (int spin = 0; spin < 2; ++spin)
        {
            RealMatrix c = spin ? Cb : Ca;
            if (ints.spherical())
                c = xt::linalg::dot(ints.c2s, c);
            factors[spin] = fitted_mo(c, *fit);
        }
        const FittedIntegrals g(factors, na, nb, n_mo);
        build_fock(g, ha, hb, solution);
        occupied_blocks(g, solution);
        fitted_.emplace(factors, solution);
    }
    else
    {
        const SpinOrbitalIntegrals g(ints.ERI, Ca, Cb, na, nb);
        build_fock(g, ha, hb, solution);
        occupied_blocks(g, solution);
        virtual_block(g, solution);
        Wabef.resize(solution.vvvv.shape());
    }
    excitations = spin_conserving_excitations(solution);
    for (int k = 0; k < history; ++k)
    {
        amplitudes[k].resize(excitations.size());
        errors[k].resize(excitations.size());
    }
    solution.t1 = solution.fov;
    solution.t2 = xt::zeros<double>({No, No, Nv, Nv});
    Fvv.resize(solution.fvv.shape());
    Foo.resize(solution.foo.shape());
    Fme.resize(solution.fov.shape());
    for (auto* block : {&tau, &tau_h, &ladder})
        block->resize(solution.t2.shape());
    Wmnij.resize(solution.oooo.shape());
    doubles_vv_.resize(solution.fvv.shape());
    doubles_oo_.resize(solution.foo.shape());
    for (auto* block : {&left, &right, &ring, &interaction})
        block->resize(solution.ovov.shape());
    for (int m = 0; m < no; ++m)
    {
        for (int e = 0; e < nv; ++e)
        {
            for (int n = 0; n < no; ++n)
            {
                for (int f = 0; f < nv; ++f)
                    interaction(m, e, n, f) = solution.oovv(m, n, e, f);
            }
        }
    }
    for (size_t k = 0; k < excitations.size(); ++k)
    {
        auto [i, j, a, b, d] = excitations[k];
        if (!std::isfinite(d))
            throw std::invalid_argument("UCCSD: nonfinite denominator");
        amplitudes[0][k] = (j < 0 ? solution.fov(i, a) : solution.oovv(i, j, a, b)) / d;
    }

    mix();
    count = 0;
    energy();
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
void UccsdCycle::update()
{
    if (trivial)
        return;
    const int no = solution.no;
    const int nv = solution.nv;
    const auto& t1 = solution.t1;
    const auto& t2 = solution.t2;
    const auto& oooo = solution.oooo;
    const auto& ooov = solution.ooov;
    const auto& oovv = solution.oovv;
    const auto& ovov = solution.ovov;
    const auto& ovvv = solution.ovvv;
    const auto& vvvv = solution.vvvv;
    const auto& foo = solution.foo;
    const auto& fvv = solution.fvv;
    const auto& fov = solution.fov;
    const auto& eps_so = solution.eps_so;

    for (int i = 0; i < no; ++i)
    {
        for (int j = 0; j < no; ++j)
        {
            for (int a = 0; a < nv; ++a)
            {
                for (int b = 0; b < nv; ++b)
                {
                    double v = t1(i, a) * t1(j, b) - t1(i, b) * t1(j, a);
                    tau(i, j, a, b) = t2(i, j, a, b) + v;
                    tau_h(i, j, a, b) = t2(i, j, a, b) + 0.5 * v;
                }
            }
        }
    }
    // ── F intermediates ──────────────────────────────────────────

    for (int a = 0; a < nv; ++a)
    {
        for (int e = 0; e < nv; ++e)
        {
            double s = fvv(a, e);
            for (int m = 0; m < no; ++m)
                s -= 0.5 * fov(m, e) * t1(m, a);
            // Fae += einsum('mf,amef->ae', t1, ovvv.T(1,0,3,2))
            // amef = ovvv(m,a,f,e)
            for (int m = 0; m < no; ++m)
            {
                for (int f = 0; f < nv; ++f)
                    s += t1(m, f) * ovvv(m, a, f, e);
            }
            Fvv(a, e) = s;
        }
    }

    const int oo = no * no;
    const int vv = nv * nv;
    const int ov = no * nv;
    // Group the occupied pair. Both virtual indices in each row are contiguous.
    for (int mn = 0; mn < oo; ++mn)
    {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nv, nv, nv, -0.5,
                    tau_h.data() + static_cast<size_t>(mn) * vv, nv, oovv.data() + static_cast<size_t>(mn) * vv, nv, 1.,
                    Fvv.data(), nv);
    }

    for (int m = 0; m < no; ++m)
    {
        for (int i = 0; i < no; ++i)
        {
            double s = foo(m, i);
            for (int e = 0; e < nv; ++e)
                s += 0.5 * fov(m, e) * t1(i, e);
            for (int n = 0; n < no; ++n)
            {
                for (int e = 0; e < nv; ++e)
                    s += t1(n, e) * ooov(m, n, i, e);
            }
            Foo(m, i) = s;
        }
    }

    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, no, no, no * vv, 0.5, oovv.data(), no * vv, tau_h.data(),
                no * vv, 1., Foo.data(), no);

    for (int m = 0; m < no; ++m)
    {
        for (int e = 0; e < nv; ++e)
        {
            double s = fov(m, e);
            for (int n = 0; n < no; ++n)
            {
                for (int f = 0; f < nv; ++f)
                    s += t1(n, f) * oovv(m, n, e, f);
            }
            Fme(m, e) = s;
        }
    }

    // ── W intermediates ──────────────────────────────────────────

    for (int m = 0; m < no; ++m)
    {
        for (int n = 0; n < no; ++n)
        {
            for (int i = 0; i < no; ++i)
            {
                for (int j = 0; j < no; ++j)
                {
                    double s = oooo(m, n, i, j);
                    for (int e = 0; e < nv; ++e)
                    {
                        s += t1(j, e) * ooov(m, n, i, e);
                        s -= t1(i, e) * ooov(m, n, j, e);
                    }
                    Wmnij(m, n, i, j) = s;
                }
            }
        }
    }

    if (!fitted_)
    {
        for (int a = 0; a < nv; ++a)
        {
            for (int b = 0; b < nv; ++b)
            {
                for (int e = 0; e < nv; ++e)
                {
                    for (int f = 0; f < nv; ++f)
                    {
                        double s = vvvv(a, b, e, f);
                        // tmp = einsum('mb,mafe->bafe', t1, ovvv)
                        // W = vvvv - tmp + tmp.transpose(1,0,2,3)
                        double tmp_baef = 0.0;
                        double tmp_abef = 0.0;
                        for (int m = 0; m < no; ++m)
                        {
                            tmp_baef += t1(m, b) * ovvv(m, a, f, e);
                            tmp_abef += t1(m, a) * ovvv(m, b, f, e);
                        }
                        s += -tmp_baef + tmp_abef;
                        Wabef(a, b, e, f) = s;
                    }
                }
            }
        }
    }
    // Wmbej: eris_ovvo(m,b,e,j) = -ovov(m,b,j,e)
    // left[mb,e,j] = sum_f <mb||ef> t_jf. Fold the ooov term into right[me,jb].
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ov * nv, no, nv, 1., ovvv.data(), nv, t1.data(), nv, 0.,
                left.data(), no);
    for (int m = 0; m < no; ++m)
    {
        for (int e = 0; e < nv; ++e)
        {
            for (int j = 0; j < no; ++j)
            {
                for (int b = 0; b < nv; ++b)
                {
                    double value = left.data()[((m * nv + b) * nv + e) * no + j] - ovov(m, b, j, e);
                    for (int n = 0; n < no; ++n)
                        value += t1(n, b) * ooov(m, n, j, e);
                    right(m, e, j, b) = value;
                }
            }
        }
    }
    // Call BLAS directly: the generic cxxblas path decomposes GEMM into GEMVs.
    // The tau-oovv-tau term occurs in both ladders. In the fitted case
    // accumulate both quarters here and contract the occupied ladder once.
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, oo, oo, vv, fitted_ ? 0.5 : 0.25, oovv.data(), vv, tau.data(),
                vv, 1., Wmnij.data(), oo);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, oo, vv, oo, 0.5, Wmnij.data(), oo, tau.data(), vv, 0.,
                ladder.data(), vv);
    if (fitted_)
    {
        fitted_->virtual_ladder(tau, ladder);
        // Z[ij,ma] = sum_ef tau_ijef <ma||ef>. Permute a,b after contraction
        // with t_mb, avoiding a dressed four-virtual intermediate.
        for (int i = 0; i < no; ++i)
        {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, no, ov, vv, 1.,
                        tau.data() + static_cast<size_t>(i) * no * vv, vv, ovvv.data(), vv, 0., left.data(), ov);
            for (int j = 0; j < no; ++j)
            {
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nv, nv, no, 0.5,
                            left.data() + static_cast<size_t>(j) * ov, nv, t1.data(), nv, 0.,
                            tau_h.data() + (static_cast<size_t>(i) * no + j) * vv, nv);
            }
        }
        for (auto [i, j, a, b, d] : excitations)
        {
            if (j >= 0)
                ladder(i, j, a, b) += tau_h(i, j, a, b) - tau_h(i, j, b, a);
        }
        fitted_->rings(solution, interaction, right, ring);
    }
    else
    {
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, vv, vv, oo, 0.25, tau.data(), vv, oovv.data(), vv, 1.,
                    Wabef.data(), vv);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, oo, vv, vv, 0.5, tau.data(), vv, Wabef.data(), vv, 1.,
                    ladder.data(), vv);
        // W[me,jb] -= <mn||ef> (t2[jn,fb]/2 + t1[jf] t1[nb]).
        for (int j = 0; j < no; ++j)
        {
            for (int b = 0; b < nv; ++b)
            {
                for (int n = 0; n < no; ++n)
                {
                    for (int f = 0; f < nv; ++f)
                        left(j, b, n, f) = 0.5 * t2(j, n, f, b) + t1(j, f) * t1(n, b);
                }
            }
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ov, ov, ov, -1., interaction.data(), ov, left.data(), ov,
                    1., right.data(), ov);
        for (int i = 0; i < no; ++i)
        {
            for (int a = 0; a < nv; ++a)
            {
                for (int m = 0; m < no; ++m)
                {
                    for (int e = 0; e < nv; ++e)
                        left(i, a, m, e) = t2(i, m, a, e);
                }
            }
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, ov, ov, ov, 1., left.data(), ov, right.data(), ov, 0.,
                    ring.data(), ov);
        for (int i = 0; i < no; ++i)
        {
            for (int a = 0; a < nv; ++a)
            {
                for (int m = 0; m < no; ++m)
                {
                    for (int e = 0; e < nv; ++e)
                    {
                        left(i, a, m, e) = t1(i, e) * t1(m, a);
                        right(i, a, m, e) = ovov(i, e, m, a);
                    }
                }
            }
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, ov, ov, ov, 1., left.data(), ov, right.data(), ov, 1.,
                    ring.data(), ov);
    }
    for (int a = 0; a < nv; ++a)
        Fvv(a, a) -= eps_so[no + a];
    for (int i = 0; i < no; ++i)
        Foo(i, i) -= eps_so[static_cast<std::size_t>(i)];

    doubles_vv_ = Fvv;
    doubles_oo_ = Foo;
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nv, nv, no, -0.5, t1.data(), nv, Fme.data(), nv, 1.,
                doubles_vv_.data(), nv);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, no, no, nv, 0.5, Fme.data(), nv, t1.data(), nv, 1.,
                doubles_oo_.data(), no);
    // Reuse the ring scratch for the two singles contractions with three virtual indices.
    for (int m = 0; m < no; ++m)
    {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, no, nv, vv, -0.5, t2.data() + static_cast<size_t>(m) * vv,
                    no * vv, ovvv.data() + static_cast<size_t>(m) * nv * vv, vv, m == 0 ? 0. : 1., left.data(), nv);
    }
    for (int j = 0; j < no; ++j)
    {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, no, vv, nv, 1., t1.data(), nv,
                    ovvv.data() + static_cast<size_t>(j) * nv * vv, vv, 0.,
                    right.data() + static_cast<size_t>(j) * no * vv, vv);
    }
    maximum = l2 = 0;
    for (size_t k = 0; k < excitations.size(); ++k)
    {
        auto [i, j, a, b, d] = excitations[k];
        double s = 0;
        if (j < 0)
        {
            s = fov(i, a);
            for (int e = 0; e < nv; ++e)
                s += t1(i, e) * Fvv(a, e);
            for (int m = 0; m < no; ++m)
                s -= t1(m, a) * Foo(m, i);
            for (int m = 0; m < no; ++m)
            {
                for (int e = 0; e < nv; ++e)
                    s += t2(i, m, a, e) * Fme(m, e);
            }
            for (int n = 0; n < no; ++n)
            {
                for (int f = 0; f < nv; ++f)
                    s -= t1(n, f) * ovov(n, a, i, f);
            }
            s += left.data()[i * nv + a];
            for (int m = 0; m < no; ++m)
            {
                for (int n = 0; n < no; ++n)
                {
                    for (int e = 0; e < nv; ++e)
                        s -= 0.5 * t2(m, n, a, e) * ooov(m, n, i, e);
                }
            }
        }
        else
        {
            s = oovv(i, j, a, b) + ladder(i, j, a, b);
            for (int e = 0; e < nv; ++e)
                s += t2(i, j, a, e) * doubles_vv_(b, e) - t2(i, j, b, e) * doubles_vv_(a, e);
            for (int m = 0; m < no; ++m)
                s -= t2(i, m, a, b) * doubles_oo_(m, j) - t2(j, m, a, b) * doubles_oo_(m, i);
            // P(ij)P(ab) ring
            s += ring(i, a, j, b) - ring(j, a, i, b) - ring(i, b, j, a) + ring(j, b, i, a);

            // + P(ij) einsum('ie,jeba->ijab', t1, ovvv)
            s += right.data()[(j * no + i) * vv + b * nv + a] - right.data()[(i * no + j) * vv + b * nv + a];

            // − P(ab) einsum('ma,ijmb->ijab', t1, ooov)
            double o1 = 0.0;
            double o2 = 0.0;
            for (int m = 0; m < no; ++m)
            {
                o1 += t1(m, a) * ooov(i, j, m, b);
                o2 += t1(m, b) * ooov(i, j, m, a);
            }
            s -= o1 - o2;
        }
        double next = s / d;
        double delta = next - (j < 0 ? t1(i, a) : t2(i, j, a, b));
        amplitudes[count][k] = next;
        errors[count][k] = delta;
        l2 += delta * delta;
        maximum = std::max(maximum, std::abs(delta));
    }
    if (!std::isfinite(l2))
        throw std::runtime_error("UCCSD: nonfinite increment");
    l2 = std::sqrt(l2);
}

void UccsdCycle::mix()
{
    if (trivial)
        return;
    auto drop = [&] {
        std::rotate(amplitudes.begin(), amplitudes.begin() + 1, amplitudes.begin() + count);
        std::rotate(errors.begin(), errors.begin() + 1, errors.begin() + count);
        --count;
        for (int i = 0; i < count; ++i)
        {
            for (int j = 0; j < count; ++j)
                gram[i][j] = gram[i + 1][j + 1];
        }
    };
    for (int i = 0; i <= count; ++i)
    {
        gram[i][count] = gram[count][i] =
            std::inner_product(errors[i].begin(), errors[i].end(), errors[count].begin(), 0.);
    }
    ++count;
    // Same bordered equations as linalg::pulay_coefficients. Call its LAPACK
    // primitive directly with bounded column-major scratch and pivot storage.
    double rhs[depth + 1]{};
    while (count > 1)
    {
        int n = count + 1;
        double matrix[(depth + 1) * (depth + 1)]{};
        int piv[depth + 1];
        for (int i = 0; i < count; ++i)
        {
            for (int j = 0; j < count; ++j)
                matrix[i * n + j] = gram[i][j];
            matrix[i * n + count] = matrix[count * n + i] = -1;
            rhs[i] = 0;
        }
        rhs[count] = -1;
        if (cxxlapack::gesv<int>(n, 1, matrix, n, piv, rhs, n) == 0 &&
            std::all_of(rhs, rhs + count, [](double x) { return std::isfinite(x); }))
            break;
        drop();
    }
    if (count == 1)
        rhs[0] = 1;
    auto& t2 = solution.t2;
    for (size_t k = 0; k < excitations.size(); ++k)
    {
        auto [i, j, a, b, d] = excitations[k];
        double value = 0;
        for (int h = 0; h < count; ++h)
            value += rhs[h] * amplitudes[h][k];
        if (j < 0)
        {
            solution.t1(i, a) = value;
        }
        else
        {
            t2(i, j, a, b) = t2(j, i, b, a) = value;
            t2(j, i, a, b) = t2(i, j, b, a) = -value;
        }
    }
    if (history == 1)
    {
        count = 0;
    }
    else if (count == history)
    {
        drop();
    }
}

void UccsdCycle::energy()
{
    double e = 0;
    const auto& t1 = solution.t1;
    for (auto [i, j, a, b, d] : excitations)
    {
        if (j < 0)
        {
            e += solution.fov(i, a) * t1(i, a);
        }
        else
        {
            e += solution.oovv(i, j, a, b) * (solution.t2(i, j, a, b) + t1(i, a) * t1(j, b) - t1(i, b) * t1(j, a));
        }
    }
    if (!std::isfinite(e))
        throw std::runtime_error("UCCSD: nonfinite energy");
    energy_change = std::abs(e - e_corr);
    e_corr = e;
}
} // namespace ATV::cpu::scf::internal
