/// @brief Instantaneous magnetic interaction −α₁·α₂/r₁₂ in restricted kinetic balance.
#include "dhf_gaunt.h"

namespace ATV::cpu::scf::internal
{
namespace
{
using C = std::complex<double>;
constexpr C imag{0., 1.};

// X = s I + σ·v for the two spins of one spatial matrix element.
struct Spin
{
    C s;
    C v[3];
};

Spin read_spin(const ComplexMatrix& p, int n, int i, int j)
{
    const C aa = .5 * p(i, j);
    const C ab = .5 * p(i, j + n);
    const C ba = .5 * p(i + n, j);
    const C bb = .5 * p(i + n, j + n);
    return {aa + bb, {ab + ba, imag * (ab - ba), aa - bb}};
}

void add_spin(ComplexMatrix& p, int n, int i, int j, const Spin& x)
{
    p(i, j) += x.s + x.v[2];
    p(i, j + n) += x.v[0] - imag * x.v[1];
    p(i + n, j) += x.v[0] + imag * x.v[1];
    p(i + n, j + n) += x.s - x.v[2];
}

// Map each original φ_i ∂aφ_j product to its raised or lowered Cartesian component.
int component(const RysPair& shift, int width, int ij, int axis)
{
    const bool down = shift.b.l == 0;
    const int j = dhf_pair::shifted(width == 1 ? 0 : 1, ij % width, axis, down);
    return j < 0 ? -1 : (ij / width) * shift.b.n_cart + j;
}
} // namespace

DhfJK::Gaunt::Gaunt(const DhfJK& jk, std::size_t cache_bytes)
{
    for (auto* block : {&jls, &kll, &kss})
        block->resize(jk.sl_.shape());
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
    // A_ma = −i σ_m σ_a is the LS current, A_ma† the SL current.
    // Sum D_ab times A_ma 2Re tr(A_mb P_SL) for J_LS. Exchange uses
    // A_ma P_SL A_mb, A_ma P_SS A_mb† and A_ma† P_LL A_mb respectively.
    // Σ_m σ_m X σ_m = 2 tr(X) I − X reduces the spin sum to the trace,
    // axial vector and symmetric part of D. In particular, LS exchange
    // sums σ_a X σ_b − 4 v_a σ_b. Cost is constant per surviving
    // quartet each iteration, with O(N²) extra space for streamed rows.
    auto apply = [&](int i, int j, int k, int l, const double d[3][3], bool reverse) {
        const Spin direct = read_spin(jk.sl_, n, l, k);
        const Spin cross = read_spin(jk.sl_, n, j, k);
        const Spin small = read_spin(jk.ss_, n, j, l);
        const Spin large = read_spin(jk.pll_, n, i, k);
        const double t = d[0][0] + d[1][1] + d[2][2];
        Spin charge{};
        Spin ls{};
        Spin ll{};
        Spin ss{};
        double current = t * direct.s.imag();
        ls.s = t * cross.s;
        ll.s = 3. * t * small.s;
        ss.s = 3. * t * large.s;
        for (int a = 0; a < 3; ++a)
        {
            const int b = (a + 1) % 3;
            const int c = (a + 2) % 3;
            const double v = reverse ? d[c][b] - d[b][c] : d[b][c] - d[c][b];
            current += v * direct.v[a].real();
            ls.s -= imag * v * cross.v[a];
            ll.s -= 3. * imag * v * small.v[a];
            ss.s += imag * v * large.v[a];
            double spin = t * direct.v[a].real() - v * direct.s.imag();
            ls.v[a] = -t * cross.v[a] + imag * v * cross.s;
            ll.v[a] = t * small.v[a] - imag * v * small.s;
            ss.v[a] = t * large.v[a] + 3. * imag * v * large.s;
            for (int r = 0; r < 3; ++r)
            {
                const double symmetric = d[a][r] + d[r][a];
                const double transposed = reverse ? d[a][r] : d[r][a];
                spin -= transposed * direct.v[r].real();
                ls.v[a] += (symmetric - 4 * transposed) * cross.v[r];
                ll.v[a] -= symmetric * small.v[r];
                ss.v[a] -= symmetric * large.v[r];
            }
            charge.v[a] = 4 * spin;
            ls.v[a] = std::conj(ls.v[a]);
        }
        charge.s = -4. * imag * current;
        // The Coulomb exchange accumulator holds SL, so add the adjoint of LS.
        ls.s = std::conj(ls.s);
        add_spin(jls, n, i, j, charge);
        add_spin(jk.ks_, n, l, i, ls);
        add_spin(kll, n, i, k, ll);
        add_spin(kss, n, j, l, ss);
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
}
} // namespace ATV::cpu::scf::internal
