/// @brief Contract spin-AO densities before transforming the two-index result.
/// For U mapping j-spinors to spin AOs, multilinearity gives U† G[U P U†] U.
/// Each small-component pair carries Pauli matrices. This avoids any
/// four-index spin transformation or complex ERI tensor.
#include "atomiverse/cpu/scf/internal/dhf_jk.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"
#include "atomiverse/cpu/scf/internal/dhf_gradient.h"
#include "atomiverse/cpu/scf/internal/x2c.h"
#include "atomiverse/cpu/scf/rys_eri.h"
#include "rys_pair.h"
#include <cmath>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::scf::internal
{
namespace
{
using C = std::complex<double>;
using Matrix = ComplexMatrix;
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

} // namespace

// Each shift changes the primitive weights and angular momentum. Prepare
// its Gaussian products once for all kets, using its own Coulomb norm
// for the same roundoff screening as the undifferentiated pair.
struct DhfJK::Bra
{
    ShellBlockPair pair;
    std::vector<RysPair> shifts;
};

DhfJK::~DhfJK() = default;

void DhfJK::large_pair()
{
    const int n = static_cast<int>(pll_.shape(0)) / 2;
    // AA and BB are Hermitian and BA = AB†. Six real nonsymmetric
    // exchange channels share a pass with the two diagonal Coulomb terms.
    std::array<JKRequest, 6> requests{};
    for (std::size_t s = 0; s < 3; ++s)
    {
        const int row = s == 2 ? n : 0;
        const int col = s == 0 ? 0 : n;
        auto& re = density_[2 * s];
        auto& im = density_[2 * s + 1];
        for (int a = 0; a < n; ++a)
        {
            for (int b = 0; b < n; ++b)
            {
                re(a, b) = pll_(row + a, col + b).real();
                im(a, b) = pll_(row + a, col + b).imag();
            }
        }
        requests[2 * s] = {&re, s == 1 ? nullptr : &coulomb_[s / 2], &exchange_[2 * s]};
        requests[2 * s + 1] = {&im, nullptr, &exchange_[2 * s + 1]};
    }
    ll_.compute(requests);
    for (int a = 0; a < n; ++a)
    {
        for (int b = 0; b < n; ++b)
        {
            jl_(a, b) = jl_(n + a, n + b) = coulomb_[0](a, b) + coulomb_[1](a, b);
            kl_(a, b) = C(exchange_[0](a, b), exchange_[1](a, b));
            kl_(a, n + b) = C(exchange_[2](a, b), exchange_[3](a, b));
            kl_(n + b, a) = std::conj(kl_(a, n + b));
            kl_(n + a, n + b) = C(exchange_[4](a, b), exchange_[5](a, b));
        }
    }
}

DhfJK::DhfJK(const IntegralView& ints, Matrix u, bool include_small) : u_(std::move(u)), pairs_(ints, 0.)
{
    if (include_small)
        small_ = std::make_unique<DhfSmall>(ints);
    ll_.prepare(ints);
    ll_.reserve_contraction(coulomb_.size(), exchange_.size());
    const auto m = u_.shape(1);
    const auto n = m / 2;
    for (auto& p : density_)
        p.resize({n, n});
    for (auto& k : exchange_)
        k.resize({n, n});
    for (auto& j : coulomb_)
        j.resize({n, n});
    for (auto* block : {&work_, &pll_, &ss_, &sl_, &jl_, &kl_, &js_, &jc_, &ks_})
        block->resize({m, m});
    if (small_)
        ks_small_.resize({m, m});
    jl_.fill(0.);
    result_.first.resize({2 * m, 2 * m});
    result_.second.resize({2 * m, 2 * m});
    result_.first.fill(0.);
    result_.second.fill(0.);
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
    std::size_t bytes = 0;
    ket_ = std::make_unique<RysProducts>(pairs_, 0.);
    const int count = static_cast<int>(derivatives_.size());
    for (int i = 0; i < count; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            const auto& a = derivatives_[i];
            const auto& b = derivatives_[j];
            Bra bra{{i, j, 0.}, {}};
            auto add_shift = [&](const native::ShellBlock& first, const native::ShellBlock& second) {
                const double norm = product_bound(first, second);
                bra.shifts.emplace_back(first, second, norm);
                bra.pair.schwarz += norm;
            };
            add_shift(a.raised, b.raised);
            if (pairs_.blocks[i].l)
                add_shift(a.lowered, b.raised);
            if (pairs_.blocks[j].l)
                add_shift(a.raised, b.lowered);
            if (pairs_.blocks[i].l && pairs_.blocks[j].l)
                add_shift(a.lowered, b.lowered);
            // Three dot products plus six cross products.
            bra.pair.schwarz *= 9 * scale;
            // Keep primitive products only for rows outside the integral cache.
            if (bytes >= 512ULL * 1024 * 1024)
            {
                bra_.push_back(std::move(bra));
            }
            else
            {
                auto& row = cache_.emplace_back();
                mixed_row(bra, row);
                bytes += row.capacity() * sizeof(Mixed);
            }
        }
    }
    if (bra_.empty())
    {
        ket_.reset();
    }
    else
    {
        // At most one entry per Cartesian quartet, with s or p on each bra.
        std::size_t ket_width = 0;
        for (const auto& ket : pairs_.pairs)
            ket_width += static_cast<std::size_t>(pairs_.blocks[ket.si].n_cart) * pairs_.blocks[ket.sj].n_cart;
        scratch_.reserve(static_cast<std::size_t>(n_cart_of(1)) * n_cart_of(1) * ket_width);
    }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): canonical shell quartet and its shifted contractions
void DhfJK::mixed_row(const Bra& bra, std::vector<Mixed>& row) const
{
    const auto& pair = bra.pair;
    const auto& a = pairs_.blocks[pair.si];
    const auto& b = pairs_.blocks[pair.sj];
    row.clear();
    for (std::size_t index = 0; index < pairs_.pairs.size(); ++index)
    {
        const auto& ket = pairs_.pairs[index];
        if (pair.schwarz * ket.schwarz <= 1e-16)
            continue;
        const auto& c = pairs_.blocks[ket.si];
        const auto& d = pairs_.blocks[ket.sj];
        const int stride = c.n_cart * d.n_cart;
        GradientPair data[81]{};
        for (const auto& shift : bra.shifts)
        {
            double values[324]{};
            shift.accumulate(ket_->pairs[index], values, 0.);
            for (int i = 0; i < a.n_cart; ++i)
            {
                for (int j = 0; j < b.n_cart; ++j)
                {
                    for (int t = 0; t < stride; ++t)
                    {
                        data[(i * b.n_cart + j) * stride + t].accumulate(a, b, i, j, shift.a.l < a.l, shift.b.l < b.l,
                                                                         values + t, stride);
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

const std::pair<Matrix, Matrix>& DhfJK::compute(const Matrix& density)
{
    const int m = static_cast<int>(u_.shape(1));
    const int n = m / 2;
    auto large = xt::range(0, m);
    auto small = xt::range(m, 2 * m);
    auto transform = [&](Matrix& out, const Matrix& u, auto rows, auto cols) {
        spinor_product(work_, u, xt::view(density, rows, cols));
        spinor_product(out, work_, u, 'N', 'C');
    };
    transform(pll_, u_, large, large);
    large_pair();
    const auto& basis = cart_.size() ? cart_ : u_;
    if (cart_.size())
        transform(pll_, basis, large, large);
    transform(ss_, basis, small, small);
    transform(sl_, basis, small, large);
    js_.fill(0.);
    jc_.fill(0.);
    ks_.fill(0.);
    if (small_)
        ks_small_.fill(0.);
    // With Q = s I + i σ·v, swapping the bra gives Q†. The ket
    // contributes only the spin trace to J and both columns to K.
    auto contract = [&](int a, int b, int c, int d, C aa, C ab) {
        const C ba = -std::conj(ab);
        const C bb = std::conj(aa);
        const double charge = pll_(c, d).real() + pll_(c + n, d + n).real();
        js_(a, b) += aa * charge;
        js_(a, b + n) += ab * charge;
        js_(a + n, b) += ba * charge;
        js_(a + n, b + n) += bb * charge;
        jc_(c, d) += (aa * ss_(b, a) + ab * ss_(b + n, a) + ba * ss_(b, a + n) + bb * ss_(b + n, a + n)).real();
        for (int t : {0, n})
        {
            ks_(a, d + t) += aa * sl_(b, c + t) + ab * sl_(b + n, c + t);
            ks_(a + n, d + t) += ba * sl_(b, c + t) + bb * sl_(b + n, c + t);
        }
    };
    auto contract_row = [&](const std::vector<Mixed>& row) {
        for (const auto& q : row)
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
    };
    for (const auto& row : cache_)
        contract_row(row);
    for (const auto& bra : bra_)
    {
        mixed_row(bra, scratch_);
        contract_row(scratch_);
    }
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            jc_(n + i, n + j) = jc_(i, j);
    }
    auto back = [&](auto out, const Matrix& u, const Matrix& a, double accumulate = 0.) {
        spinor_product(work_, a, u);
        spinor_product(out, u, work_, 'C', 'N', accumulate);
    };
    auto& [j, k] = result_;
    if (small_)
        small_->add(ss_, js_, ks_small_);
    back(xt::view(j, large, large), u_, jl_);
    back(xt::view(j, large, large), basis, jc_, 1.);
    back(xt::view(j, small, small), basis, js_);
    back(xt::view(k, large, large), u_, kl_);
    back(xt::view(k, small, large), basis, ks_);
    if (small_)
        back(xt::view(k, small, small), basis, ks_small_);
    for (int a = 0; a < m; ++a)
    {
        for (int b = 0; b < m; ++b)
            k(a, m + b) = std::conj(k(m + b, a));
    }
    hermitize(j);
    hermitize(k);
    return result_;
}
} // namespace ATV::cpu::scf::internal
