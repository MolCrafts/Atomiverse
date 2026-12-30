/// @brief Instantaneous magnetic interaction −α₁·α₂/r₁₂ in restricted kinetic balance.
#include "dhf_gaunt.h"

namespace ATV::cpu::scf::internal
{
namespace
{
using C = std::complex<double>;
constexpr C imag{0., 1.};

// Map each original φ_i ∂aφ_j product to its raised or lowered Cartesian component.
int component(const RysPair& shift, int width, int ij, int axis)
{
    const bool down = shift.b.l == 0;
    const int j = dhf_pair::shifted(width == 1 ? 0 : 1, ij % width, axis, down);
    return j < 0 ? -1 : (ij / width) * shift.b.n_cart + j;
}
} // namespace

DhfJK::Gaunt::Spin DhfJK::Gaunt::read_spin(const ComplexMatrix& p, int n, int i, int j)
{
    const C aa = .5 * p(i, j);
    const C ab = .5 * p(i, j + n);
    const C ba = .5 * p(i + n, j);
    const C bb = .5 * p(i + n, j + n);
    return {aa + bb, {-imag * (ab + ba), ab - ba, -imag * (aa - bb)}};
}

void DhfJK::Gaunt::add_spin(ComplexMatrix& p, int n, int i, int j, const Spin& x)
{
    p(i, j) += x.s + imag * x.v[2];
    p(i, j + n) += imag * x.v[0] + x.v[1];
    p(i + n, j) += imag * x.v[0] - x.v[1];
    p(i + n, j + n) += x.s - imag * x.v[2];
}

DhfJK::Gaunt::Gaunt(const DhfJK& jk, std::size_t cache_bytes)
{
    for (auto* block : {&jls, &kll, &kss})
        block->resize(jk.sl_.shape());
    for (auto* spins : {&psl, &pss, &pll, &direct_ls, &exchange_ls, &exchange_ll, &exchange_ss})
        spins->resize(jk.sl_.size() / 4);
    // The derivative distinguishes the two orientations of a shell pair.
    std::size_t width = 0;
    for (const auto& a : jk.pairs_.blocks)
    {
        for (const auto& b : jk.derivatives_)
        {
            auto& current = currents.emplace_back();
            auto shift = [&](const native::ShellBlock& shell) {
                const double norm = dhf_pair::product_bound(a, shell);
                current.bound += norm;
                current.shifts.emplace_back(a, shell, norm);
            };
            shift(b.raised);
            if (b.raised.l == 2)
                shift(b.lowered);
            current.width = n_cart_of(b.raised.l - 1);
            width += static_cast<std::size_t>(a.n_cart) * current.width;
        }
    }
    std::size_t bytes = 0;
    while (cache.size() < currents.size() && bytes < cache_bytes)
    {
        const auto index = cache.size();
        row(index, cache.emplace_back());
        bytes += cache.back().capacity() * sizeof(Quartet);
    }
    if (cache.size() == currents.size())
    {
        currents.clear();
    }
    else
    {
        scratch.reserve(9 * width);
    }
}

// Evaluate D_ab = −(φ_i ∂aφ_j | φ_k ∂bφ_l)/(4c²) once per unordered
// pair of currents. The two spinor integral families share these nine real
// values. Each current has at most two shifts and nine spatial products.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): shifted shell quartet with pair symmetry
void DhfJK::Gaunt::row(std::size_t index, std::vector<Quartet>& out) const
{
    out.clear();
    const auto& bra = currents[index];
    const auto& ab = bra.shifts.front();
    const int nij = ab.a.n_cart * bra.width;
    for (std::size_t other = 0; other <= index; ++other)
    {
        const auto& ket = currents[other];
        if (9 * dhf_pair::scale * bra.bound * ket.bound <= 1e-16)
            continue;
        const auto& cd = ket.shifts.front();
        const int nkl = cd.a.n_cart * ket.width;
        double data[27][27]{};
        for (const auto& left : bra.shifts)
        {
            for (const auto& right : ket.shifts)
            {
                double values[324]{};
                left.accumulate(right, values, 0.);
                const int stride = right.a.n_cart * right.b.n_cart;
                for (int x = 0; x < 3 * nij; ++x)
                {
                    const int ix = component(left, bra.width, x / 3, x % 3);
                    if (ix < 0)
                        continue;
                    for (int y = 0; y < 3 * nkl; ++y)
                    {
                        const int iy = component(right, ket.width, y / 3, y % 3);
                        if (iy >= 0)
                            data[x][y] -= dhf_pair::scale * values[ix * stride + iy];
                    }
                }
            }
        }
        for (int ij = 0; ij < nij; ++ij)
        {
            const int end = index == other ? ij + 1 : nkl;
            for (int kl = 0; kl < end; ++kl)
            {
                Quartet q{ab.a.ao_start + ij / bra.width,
                          ab.b.ao_start + ij % bra.width,
                          cd.a.ao_start + kl / ket.width,
                          cd.b.ao_start + kl % ket.width,
                          {}};
                double norm = 0.;
                for (int a = 0; a < 3; ++a)
                {
                    for (int b = 0; b < 3; ++b)
                    {
                        q.d[a][b] = data[3 * ij + a][3 * kl + b];
                        norm += std::abs(q.d[a][b]);
                    }
                }
                if (norm > 1e-16)
                    out.push_back(q);
            }
        }
    }
}

void DhfJK::Gaunt::contract(DhfJK& jk)
{
    jls.fill(0.);
    kll.fill(0.);
    kss.fill(0.);
    const int n = static_cast<int>(jls.shape(0)) / 2;
    // Pack and unpack the spin blocks once per spatial pair, O(N²) per
    // Fock build. The i in the Pauli basis makes all quartet weights real.
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            const auto ij = static_cast<std::size_t>(i) * n + j;
            psl[ij] = read_spin(jk.sl_, n, i, j);
            pss[ij] = read_spin(jk.ss_, n, i, j);
            pll[ij] = read_spin(jk.pll_, n, i, j);
            direct_ls[ij] = exchange_ls[ij] = exchange_ll[ij] = exchange_ss[ij] = {};
        }
    }
    // A_ma = −i σ_m σ_a is the LS current, A_ma† the SL current.
    // Sum D_ab times A_ma 2Re tr(A_mb P_SL) for J_LS. Exchange uses
    // A_ma P_SL A_mb, A_ma P_SS A_mb† and A_ma† P_LL A_mb respectively.
    // Σ_m σ_m X σ_m = 2 tr(X) I − X reduces the spin sum to the trace,
    // axial vector and symmetric part of D. In particular, LS exchange
    // sums σ_a X σ_b − 4 i v_a σ_b.
    auto apply = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t l, const double d[3][3], bool reverse) {
        const Spin& direct = psl[l * n + k];
        const Spin& cross = psl[j * n + k];
        const Spin& small = pss[j * n + l];
        const Spin& large = pll[i * n + k];
        Spin& charge = direct_ls[i * n + j];
        Spin& ls = exchange_ls[l * n + i];
        Spin& ll = exchange_ll[i * n + k];
        Spin& ss = exchange_ss[j * n + l];
        const double t = d[0][0] + d[1][1] + d[2][2];
        double current = t * direct.s.imag();
        C scalar_ls = t * cross.s;
        C scalar_ll = 3. * t * small.s;
        C scalar_ss = 3. * t * large.s;
        for (int a = 0; a < 3; ++a)
        {
            const int b = (a + 1) % 3;
            const int c = (a + 2) % 3;
            const double v = reverse ? d[c][b] - d[b][c] : d[b][c] - d[c][b];
            current -= v * direct.v[a].imag();
            scalar_ls += v * cross.v[a];
            scalar_ll += 3. * v * small.v[a];
            scalar_ss -= v * large.v[a];
            double spin = t * direct.v[a].imag() + v * direct.s.imag();
            C vector_ls = -t * cross.v[a] + v * cross.s;
            C vector_ll = t * small.v[a] - v * small.s;
            C vector_ss = t * large.v[a] + 3. * v * large.s;
            for (int r = 0; r < 3; ++r)
            {
                const double symmetric = d[a][r] + d[r][a];
                const double transposed = reverse ? d[a][r] : d[r][a];
                spin -= transposed * direct.v[r].imag();
                vector_ls += (symmetric - 4 * transposed) * cross.v[r];
                vector_ll -= symmetric * small.v[r];
                vector_ss -= symmetric * large.v[r];
            }
            charge.v[a] += C{0., 4 * spin};
            ls.v[a] += vector_ls;
            ll.v[a] += vector_ll;
            ss.v[a] += vector_ss;
        }
        charge.s -= C{0., 4 * current};
        ls.s += scalar_ls;
        ll.s += scalar_ll;
        ss.s += scalar_ss;
    };
    auto consume = [&](const std::vector<Quartet>& values) {
        for (const auto& q : values)
        {
            apply(q.i, q.j, q.k, q.l, q.d, false);
            if (q.i != q.k || q.j != q.l)
                apply(q.k, q.l, q.i, q.j, q.d, true);
        }
    };
    for (const auto& values : cache)
        consume(values);
    for (std::size_t i = cache.size(); i < currents.size(); ++i)
    {
        row(i, scratch);
        consume(scratch);
    }
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            const auto ij = static_cast<std::size_t>(i) * n + j;
            add_spin(jls, n, i, j, direct_ls[ij]);
            add_spin(kll, n, i, j, exchange_ll[ij]);
            add_spin(kss, n, i, j, exchange_ss[ij]);
            // LS was accumulated at transposed indices. Its adjoint
            // contributes to the SL block alongside Coulomb exchange.
            auto ls = exchange_ls[ij];
            ls.s = std::conj(ls.s);
            for (auto& v : ls.v)
                v = -std::conj(v);
            add_spin(jk.ks_, n, i, j, ls);
        }
    }
}
} // namespace ATV::cpu::scf::internal
