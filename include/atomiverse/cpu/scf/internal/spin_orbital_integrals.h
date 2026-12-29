#pragma once
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/spin_orbital_eri.h"
#include <vector>

namespace ATV::cpu::scf::internal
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

} // namespace ATV::cpu::scf::internal
