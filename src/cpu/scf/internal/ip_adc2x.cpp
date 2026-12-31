#include "atomiverse/cpu/scf/internal/ip_adc2x.h"
#include "atomiverse/core/random.h"

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/charged_davidson.h"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::scf::internal
{
namespace
{
// Schirmer, Cederbaum & Walter, Phys. Rev. A 28, 1237 (1983).
// The ordered-hole metric G = 2I-P has square root S = alpha I + beta P.
// Conjugating by diag(I,S) makes both couplings -SB and the exchange
// contribution E G into S E S. The other doubles terms commute with P.
constexpr double alpha = (1 + std::numbers::sqrt3) / 2;
constexpr double beta = (1 - std::numbers::sqrt3) / 2;
} // namespace

IpAdc2x::IpAdc2x(ATV::scf::internal::IpAdcSpace space, const xt::xtensor<double, 2>& mij, const linalg::RealVector& eps,
                 const Block& ovoc, const Block& ovvo, const Block& oovv, const Block& coco, const Block& ccoo)
    : space_(space), virtuals_(static_cast<int>(ovvo.shape(1))), diagonal_(space.dimension()), singles_(-mij)
{
    const int c = space.core();
    const int o = space.occupied();
    const int v = virtuals_;
    const int doubles = space.dimension() - c;
    const int pairs = doubles / v;
    coupling_.resize({static_cast<std::size_t>(doubles), static_cast<std::size_t>(c)});
    const auto p = static_cast<std::size_t>(pairs);
    holes_.resize({p, p});
    const auto ov = static_cast<std::size_t>(o) * v;
    attraction_.resize({ov, ov});
    exchange_.resize({ov, ov});
    for (int i = 0; i < c; ++i)
        diagonal_[i] = singles_(i, i);
    for (int r = 0; r < doubles; ++r)
    {
        const auto [a, j, k] = space.unpack(c + r);
        diagonal_[c + r] = eps(o + a) - eps(j) - eps(k);
        for (int i = 0; i < c; ++i)
            coupling_(r, i) = -alpha * ovoc(j, a, k, i) - beta * ovoc(k, a, j, i);
    }
    // (ji|kl) requires only two blocks since both pairs of holes
    // (j,k) and (i,l) have a core index, possibly in opposite positions.
    for (int t = 0; t < pairs; ++t)
    {
        const auto in = space.unpack(c + t);
        const int i = in.j;
        const int l = in.k;
        for (int r = 0; r < pairs; ++r)
        {
            const auto out = space.unpack(c + r);
            const int j = out.j;
            const int k = out.k;
            if (j < c)
            {
                holes_(r, t) = i < c ? ccoo(j, i, k, l) : coco(j, i, l, k);
            }
            else
            {
                holes_(r, t) = i < c ? coco(i, j, k, l) : ccoo(k, l, j, i);
            }
        }
    }
    for (int l = 0; l < o; ++l)
    {
        for (int b = 0; b < v; ++b)
        {
            for (int j = 0; j < o; ++j)
            {
                for (int a = 0; a < v; ++a)
                {
                    attraction_(j * v + a, l * v + b) = -oovv(j, l, b, a);
                    exchange_(j * v + a, l * v + b) = ovvo(j, a, b, l);
                }
            }
        }
    }
}

IpAdc2x::Vector IpAdc2x::apply(const Vector& x) const
{
    using linalg::internal::gemm;
    const int c = space_.core();
    const int o = space_.occupied();
    const int v = virtuals_;
    const int doubles = space_.dimension() - c;
    const int pairs = doubles / v;
    Vector y(space_.dimension());
    gemm('N', 'N', c, 1, c, 1, singles_.data(), c, x.data(), c, 0, y.data(), c);
    gemm('T', 'N', c, 1, doubles, 1, coupling_.data(), doubles, x.data() + c, doubles, 1, y.data(), c);
    gemm('N', 'N', doubles, 1, c, 1, coupling_.data(), doubles, x.data(), c, 0, y.data() + c, doubles);
    gemm('N', 'N', pairs, v, pairs, 1, holes_.data(), pairs, x.data() + c, pairs, 1, y.data() + c, pairs);
    for (int r = c; r < space_.dimension(); ++r)
        y[r] += diagonal_[r] * x[r];

    // Pack both orientations for the two attractions L + P L P, and
    // S x for exchange. A core spectator k admits all (j,a), a valence
    // spectator only core j. Work is O(v p² + c(ov)² + (o-c)(cv)²)
    // for p retained hole pairs, without a d by d secular matrix.
    for (int first : {0, c})
    {
        const int n = first == 0 ? c : o - c;
        if (!n)
            continue;
        const int width = (first == 0 ? o : c) * v;
        const auto size = static_cast<std::size_t>(width) * n;
        Vector input(3 * size);
        Vector output(3 * size);
        for (int s = 0; s < n; ++s)
        {
            for (int h = 0; h < width; ++h)
            {
                const auto t = static_cast<std::size_t>(s) * width + h;
                const int a = h % v;
                const int j = h / v;
                const int k = first + s;
                input[t] = x[space_.index(a, j, k)];
                input[size + t] = x[space_.index(a, k, j)];
                input[2 * size + t] = alpha * input[t] + beta * input[size + t];
            }
        }
        gemm('N', 'N', width, 2 * n, width, 1, attraction_.data(), o * v, input.data(), width, 0, output.data(), width);
        gemm('N', 'N', width, n, width, 1, exchange_.data(), o * v, input.data() + 2 * size, width, 0,
             output.data() + 2 * size, width);
        for (int s = 0; s < n; ++s)
        {
            for (int h = 0; h < width; ++h)
            {
                const auto t = static_cast<std::size_t>(s) * width + h;
                const int a = h % v;
                const int j = h / v;
                const int k = first + s;
                y[space_.index(a, j, k)] += output[t] + alpha * output[2 * size + t];
                y[space_.index(a, k, j)] += output[size + t] + beta * output[2 * size + t];
            }
        }
    }
    return y;
}

IpAdc2x::Vector IpAdc2x::roots(int count) const
{
    const int d = space_.dimension();
    if (count < 1 || count > d)
        throw std::invalid_argument("Invalid CVS-IP-ADC(2)-x root count");
    auto action = [this](const Vector& x) { return apply(x); };
    DavidsonBasis basis(action);
    const int limit = static_cast<int>(std::min<long long>(d, std::max({96LL, 8LL * count, 4LL * space_.core()})));
    // A disconnected satellite cannot enter through a residual. Rank the
    // trial coordinates by the full diagonal, leaving the bare gaps in apply.
    Vector trial = diagonal_;
    const int c = space_.core();
    const int pairs = (d - c) / virtuals_;
    for (int r = c; r < d; ++r)
    {
        const auto [a, j, k] = space_.unpack(r);
        const int p = (r - c) % pairs;
        const int ja = j * virtuals_ + a;
        const int ka = k * virtuals_ + a;
        // In S E S, the two orientations share a coordinate only for j == k.
        const double exchange =
            j == k ? exchange_(ja, ja) : alpha * alpha * exchange_(ja, ja) + beta * beta * exchange_(ka, ka);
        trial[r] += holes_(p, p) + attraction_(ja, ja) + attraction_(ka, ka) + exchange;
    }
    std::vector<int> order(d);
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(order, [&](int i, int j) { return trial[i] < trial[j]; });
    // Span the full space when the requested subspace already costs as much.
    // Otherwise seed extra low coordinates for satellites and tied roots.
    int seeds = limit == d ? d : std::max(c, 2 * count + 4);
    while (seeds < limit / 2 && trial[order[seeds]] == trial[order[seeds - 1]])
        ++seeds;
    for (int k = 0; k < seeds; ++k)
    {
        Vector x(d);
        x[order[k]] = 1;
        basis.append(std::move(x));
    }
    // A low satellite may be symmetry-decoupled from a one-hole pole
    // that lies below it only after relaxation. Include every missing
    // one-hole direction and its first Davidson correction (E-D)^-1 B_i
    // when satellites enter the trial space.
    const bool satellites =
        seeds < d && std::any_of(order.begin(), order.begin() + seeds, [c](int i) { return i >= c; });
    if (satellites)
    {
        for (int i = 0; i < c; ++i)
        {
            if (std::find(order.begin(), order.begin() + seeds, i) == order.begin() + seeds)
            {
                Vector x(d);
                x[i] = 1;
                basis.append(std::move(x));
            }
            Vector correction(d);
            for (int r = c; r < d; ++r)
                correction[r] = coupling_(r - c, i);
            precondition(correction, trial[i], diagonal_);
            basis.append(std::move(correction));
        }
        // Diagonal ranking can miss an entire symmetry sector of the
        // interacting doubles. Give each requested root an independent
        // mixture of all satellites, including both hole orientations.
        std::mt19937 generator(42);
        random::UniformReal sample(-1., 1.);
        for (int k = 0; k < count; ++k)
        {
            Vector x(d);
            std::generate(x.begin() + c, x.end(), [&] { return sample(generator); });
            basis.append(std::move(x));
        }
    }
    // Also refine neighbouring Ritz pairs so a cluster straddling the
    // requested boundary can change order before we accept its prefix.
    const int tracked = satellites ? 2 * count : count;
    // Budget sixteen directions per tracked pair, including the extra
    // satellites. Otherwise a restart can follow just a few block steps.
    const int capacity =
        static_cast<int>(std::min<long long>(d, std::max<long long>({16LL * tracked, limit, basis.size()})));
    linalg::RealMatrix store = xt::zeros<double>({capacity, capacity});
    for (int step = 0; step < 150; ++step)
    {
        const auto [values, vectors] = xt::linalg::eigh(basis.project(store));
        std::vector<Vector> corrections;
        bool done = true;
        for (int k = 0; k < tracked; ++k)
        {
            auto [x, residual] = basis.combine(xt::view(vectors, xt::all(), k));
            subtract_scaled(residual, values(k), x);
            // ||S^-1|| = 1, ||S|| = sqrt(3). This bounds the normalized
            // right residual in the original coordinates by 1e-9 Ha.
            const double square = decltype(basis)::dot(residual, residual);
            if (!(3 * square <= 1e-18))
            {
                // An eigenvalue lies within the residual norm of its Ritz value. A neighbour that
                // cannot come before the last requested root needs no further digits.
                done = done && k >= count && values(k) - std::sqrt(square) >= values(count - 1) - 1e-9;
                precondition(residual, values(k), diagonal_);
                corrections.push_back(std::move(residual));
            }
        }
        if (done)
            return {values.data(), values.data() + count};
        if (basis.size() + static_cast<int>(corrections.size()) > capacity)
        {
            // Thick restart: keep the low half of the Ritz space so that
            // nearby satellites do not have to be rediscovered each cycle.
            basis.restart_orthonormal(vectors, satellites ? capacity / 2 : seeds);
        }
        const int before = basis.size();
        for (auto& x : corrections)
            basis.append(std::move(x));
        if (basis.size() == before)
            break;
    }
    throw std::runtime_error("CVS-IP-ADC(2)-x Davidson did not converge");
}
} // namespace ATV::cpu::scf::internal
