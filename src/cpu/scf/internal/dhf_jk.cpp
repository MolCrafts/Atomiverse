/// @brief Contract spin-AO densities before transforming the two-index result.
/// For U mapping j-spinors to spin AOs, multilinearity gives U† G[U P U†] U.
/// Only the differentiated pair carries Pauli matrices. This avoids any
/// four-index spin transformation or complex ERI tensor.
#include "atomiverse/cpu/scf/internal/dhf_jk.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"
#include "atomiverse/cpu/scf/internal/x2c.h"
#include "atomiverse/cpu/scf/rys_eri.h"
#include <cmath>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::scf::internal
{
namespace
{
using C = std::complex<double>;
using Matrix = ComplexMatrix;
using linalg::c_dagger_mul;
using linalg::c_mul;
constexpr double scale = .25 / (kLightSpeedAU * kLightSpeedAU);

// Each derivative of an s or p component is one raised function plus
// a lower s term only for a matching p axis. The original primitive
// normalization stays in both contractions.
int shifted(int l, int component, int axis, bool lower)
{
    if (lower)
        return component == axis ? 0 : -1;
    if (!l)
        return axis;
    constexpr int index[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
    return index[component][axis];
}

struct GradientPair
{
    double g[3][3]{};
    void accumulate(const native::ShellBlock& a, const native::ShellBlock& b, int i, int j, bool down_a, bool down_b,
                    const double* values, int stride)
    {
        for (int t = 0; t < 3; ++t)
        {
            const int x = shifted(a.l, i, t, down_a);
            if (x < 0)
                continue;
            for (int r = 0; r < 3; ++r)
            {
                const int y = shifted(b.l, j, r, down_b);
                if (y >= 0)
                    g[t][r] += values[(x * (down_b ? 1 : n_cart_of(b.l + 1)) + y) * static_cast<std::size_t>(stride)];
            }
        }
    }
};

// Coulomb norm of the largest shifted AO product. Sum the four
// raised/lowered bounds by the triangle inequality before screening.
double product_bound(const native::ShellBlock& a, const native::ShellBlock& b)
{
    constexpr int largest = n_cart_of(2) * n_cart_of(2);
    double values[largest * largest]{};
    native::rys_eri_block(a, b, a, b, values);
    double maximum = 0;
    const int width = a.n_cart * b.n_cart;
    for (int i = 0; i < width; ++i)
        maximum = std::max(maximum, std::abs(values[static_cast<std::size_t>(i) * (width + 1)]));
    return std::sqrt(maximum);
}

void large_pair(const ExactJK& ll, const Matrix& density, Matrix& j, Matrix& k)
{
    const int n = static_cast<int>(density.shape(0)) / 2;
    // AA and BB are Hermitian and BA = AB†. Six real nonsymmetric
    // exchange channels share a pass with the two diagonal Coulomb terms.
    std::array<RealMatrix, 6> p;
    std::array<RealMatrix, 6> exchange;
    std::array<RealMatrix, 2> coulomb;
    std::array<JKRequest, 6> requests{};
    for (std::size_t s = 0; s < 3; ++s)
    {
        const int row = s == 2 ? n : 0;
        const int col = s == 0 ? 0 : n;
        auto& re = p[2 * s];
        auto& im = p[2 * s + 1];
        re.resize({static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
        im.resize({static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
        for (int a = 0; a < n; ++a)
        {
            for (int b = 0; b < n; ++b)
            {
                re(a, b) = density(row + a, col + b).real();
                im(a, b) = density(row + a, col + b).imag();
            }
        }
        requests[2 * s] = {&re, s == 1 ? nullptr : &coulomb[s / 2], &exchange[2 * s]};
        requests[2 * s + 1] = {&im, nullptr, &exchange[2 * s + 1]};
    }
    ll.compute(requests);
    for (int a = 0; a < n; ++a)
    {
        for (int b = 0; b < n; ++b)
        {
            j(a, b) = j(n + a, n + b) = coulomb[0](a, b) + coulomb[1](a, b);
            k(a, b) = C(exchange[0](a, b), exchange[1](a, b));
            k(a, n + b) = C(exchange[2](a, b), exchange[3](a, b));
            k(n + b, a) = std::conj(k(a, n + b));
            k(n + a, n + b) = C(exchange[4](a, b), exchange[5](a, b));
        }
    }
}
} // namespace

DhfJK::DhfJK(const IntegralView& ints, Matrix u) : u_(std::move(u)), pairs_(ints, 0.)
{
    ll_.prepare(ints);
    if (ints.spherical())
        cart_ = c_mul(block_diag_real(ints.c2s), u_);
    derivatives_.reserve(pairs_.blocks.size());
    for (const auto& block : pairs_.blocks)
    {
        auto& d = derivatives_.emplace_back(Derivative{block, block, {}});
        for (int p = 0; p < block.n_prim; ++p)
            d.coefficients.push_back(-2 * block.alpha[p] * block.coeff[p]);
        d.raised.coeff = d.coefficients.data();
        d.raised.n_cart = n_cart_of(++d.raised.l);
        if (block.l > 0)
        {
            d.lowered.l = 0;
            d.lowered.n_cart = 1;
        }
    }
    // A differentiated pair can be large even if its ordinary overlap
    // is tiny. Only the undifferentiated ket uses the ordinary Schwarz list.
    const int count = static_cast<int>(derivatives_.size());
    for (int i = 0; i < count; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            const auto& a = derivatives_[i];
            const auto& b = derivatives_[j];
            double bound = product_bound(a.raised, b.raised);
            if (pairs_.blocks[i].l)
                bound += product_bound(a.lowered, b.raised);
            if (pairs_.blocks[j].l)
                bound += product_bound(a.raised, b.lowered);
            if (pairs_.blocks[i].l && pairs_.blocks[j].l)
                bound += product_bound(a.lowered, b.lowered);
            // Three dot products plus six cross products.
            bra_.push_back({i, j, 9 * scale * bound});
        }
    }
    // Cache canonical bra rows up to a fixed budget. Remaining rows
    // are contracted directly with the same quadrature.
    std::size_t bytes = 0;
    for (const auto& pair : bra_)
    {
        if (bytes >= 512ULL * 1024 * 1024)
            break;
        auto& row = cache_.emplace_back();
        mixed_row(pair, row);
        bytes += row.capacity() * sizeof(Mixed);
    }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): canonical shell quartet and its shifted contractions
void DhfJK::mixed_row(const ShellBlockPair& pair, std::vector<Mixed>& row) const
{
    const auto& a = pairs_.blocks[pair.si];
    const auto& b = pairs_.blocks[pair.sj];
    const auto& da = derivatives_[pair.si];
    const auto& db = derivatives_[pair.sj];
    row.clear();
    for (const auto& ket : pairs_.pairs)
    {
        if (pair.schwarz * ket.schwarz <= 1e-16)
            continue;
        const auto& c = pairs_.blocks[ket.si];
        const auto& d = pairs_.blocks[ket.sj];
        const int stride = c.n_cart * d.n_cart;
        GradientPair data[81]{};
        for (int x = 0; x <= a.l; ++x)
        {
            for (int y = 0; y <= b.l; ++y)
            {
                double values[324]{};
                native::rys_eri_block(x ? da.lowered : da.raised, y ? db.lowered : db.raised, c, d, values);
                for (int i = 0; i < a.n_cart; ++i)
                {
                    for (int j = 0; j < b.n_cart; ++j)
                    {
                        for (int t = 0; t < stride; ++t)
                        {
                            data[(i * b.n_cart + j) * stride + t].accumulate(a, b, i, j, x != 0, y != 0, values + t,
                                                                             stride);
                        }
                    }
                }
            }
        }
        for (int ij = 0; ij < a.n_cart * b.n_cart; ++ij)
        {
            const int i = a.ao_start + ij / b.n_cart;
            const int j = b.ao_start + ij % b.n_cart;
            if (i < j)
                continue;
            for (int kl = 0; kl < stride; ++kl)
            {
                const int k = c.ao_start + kl / d.n_cart;
                const int l = d.ao_start + kl % d.n_cart;
                if (k < l)
                    continue;
                const auto& g = data[ij * stride + kl].g;
                const double s = scale * (g[0][0] + g[1][1] + g[2][2]);
                const double x = scale * (g[1][2] - g[2][1]);
                const double y = scale * (g[2][0] - g[0][2]);
                const double z = scale * (g[0][1] - g[1][0]);

                if (std::abs(s) + std::abs(x) + std::abs(y) + std::abs(z) > 1e-16)
                    row.push_back({i, j, k, l, s, x, y, z});
            }
        }
    }
}

std::pair<Matrix, Matrix> DhfJK::compute(const Matrix& density) const
{
    const int m = static_cast<int>(u_.shape(1));
    const int n = m / 2;
    auto large = xt::range(0, m);
    auto small = xt::range(m, 2 * m);
    auto transform = [&](const Matrix& u, auto rows, auto cols) {
        return c_mul(c_mul(u, xt::view(density, rows, cols)), adjoint(u));
    };
    auto jl = zeros(m, m);
    auto kl = zeros(m, m);
    const auto pll = transform(u_, large, large);
    large_pair(ll_, pll, jl, kl);
    const auto& basis = cart_.size() ? cart_ : u_;
    const auto& p = cart_.size() ? transform(basis, large, large) : pll;
    const auto ss = transform(basis, small, small);
    const auto sl = transform(basis, small, large);
    auto js = zeros(m, m);
    auto jc = zeros(m, m);
    auto ks = zeros(m, m);
    // With Q = s I + i σ·v, swapping the bra gives Q†. The ket
    // contributes only the spin trace to J and both columns to K.
    auto contract = [&](int a, int b, int c, int d, C aa, C ab) {
        const C ba = -std::conj(ab);
        const C bb = std::conj(aa);
        const double charge = p(c, d).real() + p(c + n, d + n).real();
        js(a, b) += aa * charge;
        js(a, b + n) += ab * charge;
        js(a + n, b) += ba * charge;
        js(a + n, b + n) += bb * charge;
        jc(c, d) += (aa * ss(b, a) + ab * ss(b + n, a) + ba * ss(b, a + n) + bb * ss(b + n, a + n)).real();
        for (int t : {0, n})
        {
            ks(a, d + t) += aa * sl(b, c + t) + ab * sl(b + n, c + t);
            ks(a + n, d + t) += ba * sl(b, c + t) + bb * sl(b + n, c + t);
        }
    };
    std::vector<Mixed> scratch;
    for (std::size_t r = 0; r < bra_.size(); ++r)
    {
        if (r >= cache_.size())
            mixed_row(bra_[r], scratch);
        for (const auto& q : r < cache_.size() ? cache_[r] : scratch)
        {
            const C aa(q.s, q.z);
            const C ab(q.y, q.x);
            contract(q.a, q.b, q.c, q.d, aa, ab);
            if (q.a != q.b)
                contract(q.b, q.a, q.c, q.d, std::conj(aa), -ab);
            if (q.c != q.d)
            {
                contract(q.a, q.b, q.d, q.c, aa, ab);
                if (q.a != q.b)
                    contract(q.b, q.a, q.d, q.c, std::conj(aa), -ab);
            }
        }
    }
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            jc(n + i, n + j) = jc(i, j);
    }
    auto back = [](const Matrix& u, const Matrix& a) { return c_dagger_mul(u, c_mul(a, u)); };
    auto j = zeros(2 * m, 2 * m);
    auto k = zeros(2 * m, 2 * m);
    xt::view(j, large, large) = back(u_, jl) + back(basis, jc);
    xt::view(j, small, small) = back(basis, js);
    xt::view(k, large, large) = back(u_, kl);
    const auto mixed = back(basis, ks);
    xt::view(k, small, large) = mixed;
    xt::view(k, large, small) = adjoint(mixed);
    hermitize(j);
    hermitize(k);
    return {std::move(j), std::move(k)};
}
} // namespace ATV::cpu::scf::internal
