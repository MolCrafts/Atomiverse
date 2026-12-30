/// @brief Pure small-component Coulomb and exchange in a real Cartesian basis.
#include "atomiverse/cpu/scf/internal/x2c.h"
#include "dhf_pair.h"
#include <cmath>

namespace ATV::cpu::scf::internal
{
namespace
{
// (σ·∇a)(σ·∇b) = I ∇a·∇b + iσ·(∇a×∇b). Map each nonzero
// derivative product into one of the four channels of the AO pair.
struct Channel
{
    int pair, axis, offset, sign;
};

struct ShiftMap
{
    Channel terms[81];
    int count = 0;

    ShiftMap(const native::ShellBlock& a, const native::ShellBlock& b, const RysPair& shift)
    {
        for (int ij = 0; ij < a.n_cart * b.n_cart; ++ij)
        {
            const int i = ij / b.n_cart;
            const int j = ij % b.n_cart;
            if (a.ao_start + i < b.ao_start + j)
                continue;
            for (int u = 0; u < 3; ++u)
            {
                const int x = shifted(a.l, i, u, shift.a.l < a.l);
                if (x < 0)
                    continue;
                for (int v = 0; v < 3; ++v)
                {
                    const int y = shifted(b.l, j, v, shift.b.l < b.l);
                    if (y < 0)
                        continue;
                    const int axis = u == v ? 0 : 4 - u - v;
                    const int sign = (v + 1) % 3 == u ? -1 : 1;
                    terms[count++] = {ij, axis, x * shift.b.n_cart + y, sign};
                }
            }
        }
    }
};
} // namespace

// Each pair contributes (2c)^-2. Accumulate the 4x4 real channel tensor
// T(mu,nu) once per unordered pair of pairs, with O(N^4) worst-case work.
// The largest shifted quartet is dddd even though the original shells stop at p.
void DhfJK::small_row(std::size_t index, std::vector<Small>& row) const
{
    constexpr double scale = .25 / (kLightSpeedAU * kLightSpeedAU);
    const auto& left = bra_[index];
    const auto& a = pairs_.blocks[left.pair.si];
    const auto& b = pairs_.blocks[left.pair.sj];
    row.clear();
    for (std::size_t k = 0; k <= index; ++k)
    {
        const auto& right = bra_[k];
        if (left.pair.schwarz * right.pair.schwarz <= 1e-16)
            continue;
        const auto& c = pairs_.blocks[right.pair.si];
        const auto& d = pairs_.blocks[right.pair.sj];
        const int stride = c.n_cart * d.n_cart;
        Small tiles[81]{};
        for (const auto& ab : left.shifts)
        {
            const ShiftMap p(a, b, ab);
            for (const auto& cd : right.shifts)
            {
                const ShiftMap q(c, d, cd);
                double values[1296]{};
                ab.accumulate(cd, values, 0.);
                const auto width = static_cast<std::size_t>(cd.a.n_cart) * cd.b.n_cart;
                for (int i = 0; i < p.count; ++i)
                {
                    const auto& x = p.terms[i];
                    const auto* block = values + x.offset * width;
                    for (int j = 0; j < q.count; ++j)
                    {
                        const auto& y = q.terms[j];
                        tiles[x.pair * stride + y.pair].t[x.axis][y.axis] += x.sign * y.sign * block[y.offset];
                    }
                }
            }
        }
        for (int ij = 0; ij < a.n_cart * b.n_cart; ++ij)
        {
            for (int kl = 0; kl < stride && (index != k || kl <= ij); ++kl)
            {
                auto& tile = tiles[ij * stride + kl];
                double norm = 0;
                for (auto& channel : tile.t)
                {
                    for (double& value : channel)
                    {
                        value *= scale * scale;
                        norm += std::abs(value);
                    }
                }
                if (norm <= 1e-16)
                    continue;
                tile.a = a.ao_start + ij / b.n_cart;
                tile.b = b.ao_start + ij % b.n_cart;
                tile.c = c.ao_start + kl / d.n_cart;
                tile.d = d.ao_start + kl % d.n_cart;
                row.push_back(tile);
            }
        }
    }
}

void DhfJK::small_pair()
{
    using C = std::complex<double>;
    const int n = static_cast<int>(ss_.shape(0)) / 2;
    kss_.fill(0.);
    // B = (I, iσx, iσy, iσz). For Hermitian D, reversing a pair
    // conjugates tr(B_mu D_ba), so both orientations share its real part.
    auto charge = [&](int a, int b) {
        const C p = ss_(b, a);
        const C q = ss_(b + n, a);
        const C r = ss_(b, a + n);
        const C s = ss_(b + n, a + n);
        const double weight = a == b ? 1. : 2.;
        return std::array{weight * (p + s).real(), -weight * (q + r).imag(), weight * (q - r).real(),
                          weight * (s - p).imag()};
    };
    auto add_coulomb = [&](int a, int b, const std::array<double, 4>& j) {
        const C u(j[0], j[3]);
        const C v(j[2], j[1]);
        js_(a, b) += u;
        js_(a, b + n) += v;
        js_(a + n, b) -= std::conj(v);
        js_(a + n, b + n) += std::conj(u);
        if (a != b)
        {
            js_(b, a) += std::conj(u);
            js_(b, a + n) -= v;
            js_(b + n, a) += std::conj(v);
            js_(b + n, a + n) += u;
        }
    };
    // For distinct pairs the transposed tile supplies exactly K_ad†:
    // (B_mu D_bc B_nu)† = B_nu† D_cb B_mu†. Accumulate both blocks
    // from one contraction. Equal pairs already enumerate both orientations.
    auto exchange = [&](const Small& tile, int a, int b, int c, int d, double left, double right, bool distinct) {
        const C aa = ss_(b, c);
        const C ab = ss_(b, c + n);
        const C ba = ss_(b + n, c);
        const C bb = ss_(b + n, c + n);
        // Nonzero entries in columns 0 and 1 of each oriented B_mu.
        const C first[] = {1., C(0., left), -left, C(0., left)};
        const C second[] = {1., C(0., left), left, C(0., -left)};
        C k[2][2]{};
        for (int mu = 0; mu < 4; ++mu)
        {
            const auto& t = tile.t[mu];
            const C u(t[0], right * t[3]);
            const C v(right * t[2], right * t[1]);
            const bool flip = mu == 1 || mu == 2;
            k[flip][0] += first[mu] * (aa * u - ab * std::conj(v));
            k[flip][1] += first[mu] * (aa * v + ab * std::conj(u));
            k[!flip][0] += second[mu] * (ba * u - bb * std::conj(v));
            k[!flip][1] += second[mu] * (ba * v + bb * std::conj(u));
        }
        for (int i = 0; i < 2; ++i)
        {
            for (int j = 0; j < 2; ++j)
            {
                kss_(a + i * n, d + j * n) += k[i][j];
                if (distinct)
                    kss_(d + j * n, a + i * n) += std::conj(k[i][j]);
            }
        }
    };
    auto apply = [&](const std::vector<Small>& row) {
        for (const auto& t : row)
        {
            const bool distinct = t.a != t.c || t.b != t.d;
            const auto ab = charge(t.a, t.b);
            const auto cd = charge(t.c, t.d);
            std::array<double, 4> jab{};
            std::array<double, 4> jcd{};
            for (int i = 0; i < 4; ++i)
            {
                for (int j = 0; j < 4; ++j)
                {
                    jab[i] += t.t[i][j] * cd[j];
                    jcd[j] += t.t[i][j] * ab[i];
                }
            }
            add_coulomb(t.a, t.b, jab);
            if (distinct)
                add_coulomb(t.c, t.d, jcd);
            exchange(t, t.a, t.b, t.c, t.d, 1., 1., distinct);
            if (t.a != t.b)
                exchange(t, t.b, t.a, t.c, t.d, -1., 1., distinct);
            if (t.c != t.d)
            {
                exchange(t, t.a, t.b, t.d, t.c, 1., -1., distinct);
                if (t.a != t.b)
                    exchange(t, t.b, t.a, t.d, t.c, -1., -1., distinct);
            }
        }
    };
    for (const auto& row : small_cache_)
        apply(row);
    for (std::size_t i = small_cache_.size(); i < bra_.size(); ++i)
    {
        small_row(i, small_scratch_);
        apply(small_scratch_);
    }
}
} // namespace ATV::cpu::scf::internal
