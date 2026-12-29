/// Gauss & Stanton, JCP 103, 3561 (1995), Table III, using Coulomb-metric factors.
#include "atomiverse/cpu/scf/internal/df_uccsd.h"
#include "atomiverse/cpu/scf/internal/fitted_mo.h"
#include <cblas.h>

namespace ATV::cpu::scf::internal
{
FittedIntegrals::FittedIntegrals(const std::array<RealMatrix, 2>& factors, int na, int nb, int n)
    : stride_(n * (n + 1) / 2)
{
    const int aux = static_cast<int>(factors[0].shape(0));
    const int no = na + nb;
    orbitals_.resize(size_t{2} * n);
    pairs_.resize(size_t{2} * stride_);
    RealMatrix all = RealMatrix::from_shape(std::array{aux, 2 * stride_});
    int occupied = 0;
    int last = 2 * stride_;
    for (int spin = 0; spin < 2; ++spin)
    {
        const int o = spin ? nb : na;
        for (int p = 0; p < n; ++p)
        {
            const int so = p < o ? (spin ? na : 0) + p : no + (spin ? n - na : 0) + p - o;
            orbitals_[so] = {p, spin};
            for (int q = 0; q <= p; ++q)
            {
                const int pq = symmetric_pair(p, q);
                const int col = q < o ? occupied++ : --last;
                pairs_[spin * stride_ + pq] = col;
                std::copy_n(&factors[spin](0, pq), aux, &all(0, col));
            }
        }
    }
    products_.resize(std::array{occupied, 2 * stride_});
    cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, occupied, 2 * stride_, aux, 1., all.data(), aux, all.data(),
                aux, 0., products_.data(), occupied);
}

double FittedIntegrals::operator()(int p, int q, int r, int s) const
{
    const auto chem = [this](SpinOrbital a, SpinOrbital b, SpinOrbital c, SpinOrbital d) {
        if (a.spin != b.spin || c.spin != d.spin)
            return 0.;
        const int ab = pairs_[a.spin * stride_ + symmetric_pair(a.spat, b.spat)];
        const int cd = pairs_[c.spin * stride_ + symmetric_pair(c.spat, d.spat)];
        return products_(std::min(ab, cd), std::max(ab, cd));
    };
    return chem(orbital(p), orbital(r), orbital(q), orbital(s)) - chem(orbital(p), orbital(s), orbital(q), orbital(r));
}

DfUccsd::DfUccsd(const std::array<RealMatrix, 2>& factors, const CCSDSolution& s)
{
    const int aux = static_cast<int>(factors[0].shape(0));
    const int vmax = std::max(s.n_vir_a, s.n_vir_b);
    for (int spin = 0; spin < 2; ++spin)
    {
        auto& ch = spin_[spin];
        ch.o = spin ? s.n_beta : s.n_alpha;
        ch.v = spin ? s.n_vir_b : s.n_vir_a;
        ch.first_o = spin ? s.n_alpha : 0;
        ch.first_v = spin ? s.n_vir_a : 0;
        ch.vv.resize(std::array{aux, ch.v * (ch.v + 1) / 2});
        for (int a = 0; a < ch.v; ++a)
        {
            std::copy_n(&factors[spin](0, symmetric_pair(ch.o + a, ch.o)), static_cast<size_t>(a + 1) * aux,
                        &ch.vv(0, symmetric_pair(a, 0)));
        }
    }
    // Cache <ma||ef> with the ef columns in the independent tau order
    // (alpha first for mixed pairs), including the reversed ma channel.
    for (int a = 0; a < 2; ++a)
    {
        for (int b = 0; b < 2; ++b)
        {
            const auto& u = spin_[a];
            const auto& v = spin_[b];
            const auto& e = spin_[std::min(a, b)];
            const auto& f = spin_[std::max(a, b)];
            auto& block = ovvv_[a][b];
            if (!u.o || !v.o || !u.v || !v.v)
                continue;
            block.resize(std::array{u.o * v.v, e.v * f.v});
            for (int m = 0; m < u.o; ++m)
            {
                for (int x = 0; x < v.v; ++x)
                {
                    for (int y = 0; y < e.v; ++y)
                    {
                        std::copy_n(&s.ovvv(m + u.first_o, x + v.first_v, y + e.first_v, f.first_v), f.v,
                                    &block(m * v.v + x, y * f.v));
                    }
                }
            }
        }
    }
    for (int i = 0; i < s.no; ++i)
    {
        for (int a = 0; a < s.nv; ++a)
        {
            transitions_[1 + static_cast<int>(i >= s.n_alpha) - static_cast<int>(a >= s.n_vir_a)].push_back({i, a});
        }
    }
    size_t largest = 0;
    for (const auto& group : transitions_)
        largest = std::max(largest, group.size());
    // The spin-conserving transition block also bounds pairs * vv in each ladder channel.
    for (auto* array : {&x_, &y_, &w_, &z_})
        array->resize(largest * largest);
    const auto omax = static_cast<size_t>(std::max(s.n_alpha, s.n_beta));
    const size_t ov = omax * vmax;
    z_.resize(std::max(z_.size(), omax * omax * ov));
    const size_t pairs = std::max(omax * (omax - 1) / 2, static_cast<size_t>(s.n_alpha) * s.n_beta);
    occupied_.resize(pairs * pairs);
    input_.resize(ov * ov);
    output_.resize(ov * ov);
    rows_.resize(static_cast<size_t>(tile) * tile * aux);
    panel_.resize(static_cast<size_t>(tile) * tile * vmax * vmax);
    coulomb_.resize(static_cast<size_t>(tile) * tile * vmax * (vmax + 1) / 2);
}

// In each independent ij channel, 1/2 sum_ef <ab||ef> tau_ijef reduces to
// sum_ef (ae|bf) tau_ijef by antisymmetry. Stream the lower (a,e) tile
// triangle. The transpose gives the partner tile since B(b,f) = B(f,b).
// Virtual scratch O(tile² v² + o² v²), work O((naux + o²) v⁴).
// NOLINTNEXTLINE(readability-function-cognitive-complexity): nested orbital tiles and packed spin pairs
void DfUccsd::ladders(const CCSDSolution& s, const Tensor& tau, Tensor& ladder)
{
    for (int first = 0; first < 2; ++first)
    {
        for (int second = first; second < 2; ++second)
        {
            const auto& u = spin_[first];
            const auto& v = spin_[second];
            const bool same = first == second;
            const int pairs = same ? u.o * (u.o - 1) / 2 : u.o * v.o;
            const int vv = u.v * v.v;
            if (!pairs || !vv || (same && u.v < 2))
                continue;
            const int aux = static_cast<int>(u.vv.shape(0));
            const int packed = v.v * (v.v + 1) / 2;
            int row = 0;
            for (int i = 0; i < u.o; ++i)
            {
                for (int j = 0; j < (same ? i : v.o); ++j, ++row)
                {
                    const int m = i + u.first_o;
                    const int n = j + v.first_o;
                    for (int a = 0; a < u.v; ++a)
                    {
                        const size_t offset = static_cast<size_t>(row) * vv + static_cast<size_t>(a) * v.v;
                        std::copy_n(&tau(m, n, a + u.first_v, v.first_v), v.v, input_.data() + offset);
                        std::copy_n(&s.oovv(m, n, a + u.first_v, v.first_v), v.v, x_.data() + offset);
                    }
                    int col = 0;
                    for (int k = 0; k < u.o; ++k)
                    {
                        const int p = k + u.first_o;
                        for (int l = 0; l < (same ? k : v.o); ++l, ++col)
                        {
                            const int q = l + v.first_o;
                            double w = s.oooo(m, n, p, q);
                            for (int e = v.first_v; e < v.first_v + v.v; ++e)
                                w += s.t1(q, e) * s.ooov(m, n, p, e);
                            for (int e = u.first_v; e < u.first_v + u.v; ++e)
                                w -= s.t1(p, e) * s.ooov(m, n, q, e);
                            occupied_[static_cast<size_t>(row) * pairs + col] = w;
                        }
                    }
                }
            }
            // Both ladders contribute 1/4 <mn||ef> tau_ijef to W_mnij. Mixed ef
            // has two equivalent orders, while equal spins retain the full ef sum.
            // One mn order absorbs the 1/2 in W^T tau. For P independent occupied
            // pairs and V virtual products this costs O(P² V) work and O(P²) scratch.
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, pairs, pairs, vv, same ? 0.5 : 1., x_.data(), vv,
                        input_.data(), vv, 1., occupied_.data(), pairs);
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, pairs, vv, pairs, 1., occupied_.data(), pairs,
                        input_.data(), vv, 0., output_.data(), vv);
            for (int a = 0; a < u.v; a += tile)
            {
                const int na = std::min(tile, u.v - a);
                for (int e = 0; e <= a; e += tile)
                {
                    const int ne = std::min(tile, u.v - e);
                    for (int x = 0; x < na; ++x)
                    {
                        for (int y = 0; y < ne; ++y)
                        {
                            std::copy_n(&u.vv(0, symmetric_pair(a + x, e + y)), aux,
                                        rows_.data() + (static_cast<size_t>(x) * ne + y) * aux);
                        }
                    }
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, na * ne, packed, aux, 1., rows_.data(), aux,
                                v.vv.data(), aux, 0., coulomb_.data(), packed);
                    const int ab = na * v.v;
                    const int ef = ne * v.v;
                    for (int x = 0; x < na; ++x)
                    {
                        for (int b = 0; b < v.v; ++b)
                        {
                            for (int y = 0; y < ne; ++y)
                            {
                                auto* dst = panel_.data() + (static_cast<size_t>(x) * v.v + b) * ef +
                                            static_cast<size_t>(y) * v.v;
                                const auto* src = coulomb_.data() + (static_cast<size_t>(x) * ne + y) * packed;
                                for (int f = 0; f < v.v; ++f)
                                    dst[f] = src[symmetric_pair(b, f)];
                            }
                        }
                    }
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, pairs, ab, ef, 1.,
                                input_.data() + static_cast<size_t>(e) * v.v, vv, panel_.data(), ef, 1.,
                                output_.data() + static_cast<size_t>(a) * v.v, vv);
                    if (a != e)
                    {
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, pairs, ef, ab, 1.,
                                    input_.data() + static_cast<size_t>(a) * v.v, vv, panel_.data(), ef, 1.,
                                    output_.data() + static_cast<size_t>(e) * v.v, vv);
                    }
                }
            }
            // Z[ij,ma] = sum_ef tau_ijef <ma||ef>. The singles contribution
            // is (Z^T t1 - t1^T Z)/2. Both mixed-spin ef orders contribute.
            const double scale = same ? 0.5 : 1.;
            const int ma = v.o * u.v;
            const int mb = u.o * v.v;
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, pairs, ma, vv, scale, input_.data(), vv,
                        ovvv_[second][first].data(), vv, 0., z_.data(), ma);
            for (int ij = 0; ij < pairs; ++ij)
            {
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, u.v, v.v, v.o, 1.,
                            z_.data() + static_cast<size_t>(ij) * ma, u.v, &s.t1(v.first_o, v.first_v), s.nv, 1.,
                            output_.data() + static_cast<size_t>(ij) * vv, v.v);
            }
            if (!same)
            {
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, pairs, mb, vv, scale, input_.data(), vv,
                            ovvv_[first][second].data(), vv, 0., z_.data(), mb);
            }
            for (int ij = 0; ij < pairs; ++ij)
            {
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, u.v, v.v, u.o, -1., &s.t1(u.first_o, u.first_v),
                            s.nv, z_.data() + static_cast<size_t>(ij) * mb, v.v, 1.,
                            output_.data() + static_cast<size_t>(ij) * vv, v.v);
            }
            row = 0;
            for (int i = 0; i < u.o; ++i)
            {
                for (int j = 0; j < (same ? i : v.o); ++j, ++row)
                {
                    for (int a = 0; a < u.v; ++a)
                    {
                        for (int b = 0; b < (same ? a : v.v); ++b)
                        {
                            ladder(i + u.first_o, j + v.first_o, a + u.first_v, b + v.first_v) =
                                output_[row * vv + a * v.v + b];
                        }
                    }
                }
            }
        }
    }
}

// A particle-hole pair has spin change d=0,+1,-1. W couples d to d,
// whereas T and the antisymmetrized interaction couple d to -d.
void DfUccsd::rings(const CCSDSolution& s, const Tensor& interaction, const Tensor& right, Tensor& ring)
{
    for (int d = 0; d < 3; ++d)
    {
        const auto& direct = transitions_[d];
        const auto& opposite = transitions_[2 - d];
        const int n = static_cast<int>(direct.size());
        const int k = static_cast<int>(opposite.size());
        if (!n || !k)
            continue;
        for (int p = 0; p < n; ++p)
        {
            const auto [m, e] = direct[p];
            for (int q = 0; q < n; ++q)
            {
                const auto [j, b] = direct[q];
                w_[p * n + q] = right(m, e, j, b);
            }
            for (int q = 0; q < k; ++q)
            {
                const auto [l, f] = opposite[q];
                x_[p * k + q] = interaction(m, e, l, f);
                y_[p * k + q] = 0.5 * s.t2(m, l, f, e) + s.t1(m, f) * s.t1(l, e);
            }
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, n, k, -1., x_.data(), k, y_.data(), k, 1., w_.data(),
                    n);
        for (int p = 0; p < k; ++p)
        {
            const auto [i, a] = opposite[p];
            for (int q = 0; q < n; ++q)
            {
                const auto [m, e] = direct[q];
                x_[p * n + q] = s.t2(i, m, a, e);
                y_[p * n + q] = s.t1(i, e) * s.t1(m, a);
            }
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, k, n, n, 1., x_.data(), n, w_.data(), n, 0., z_.data(),
                    n);
        for (int p = 0; p < n; ++p)
        {
            const auto [m, e] = direct[p];
            for (int q = 0; q < n; ++q)
            {
                const auto [j, b] = direct[q];
                w_[p * n + q] = s.ovov(m, b, j, e);
            }
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, k, n, n, 1., y_.data(), n, w_.data(), n, 1., z_.data(),
                    n);
        for (int p = 0; p < k; ++p)
        {
            const auto [i, a] = opposite[p];
            for (int q = 0; q < n; ++q)
            {
                const auto [j, b] = direct[q];
                ring(i, a, j, b) = z_[p * n + q];
            }
        }
    }
}
} // namespace ATV::cpu::scf::internal
