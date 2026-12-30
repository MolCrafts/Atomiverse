/// @brief Non-Dyson IP-ADC(3), Banerjee & Sokolov, J. Chem. Phys. 151, 224112 (2019).
#include "atomiverse/cpu/scf/internal/uadc3_ip.h"
#include "atomiverse/cpu/scf/internal/charged_davidson.h"
#include "atomiverse/cpu/scf/internal/spin_orbital_integrals.h"
#include <cblas.h>

namespace ATV::cpu::scf::internal
{
namespace
{
using Matrix = xt::xtensor<double, 2>;
using Tensor = xt::xtensor<double, 4>;
using Pairs = std::vector<std::pair<int, int>>;

// Row-major pair panels. Empty spin blocks contribute zero.
Matrix product(const Matrix& left, const Matrix& right)
{
    const int m = static_cast<int>(left.shape(0));
    const int k = static_cast<int>(left.shape(1));
    const int n = static_cast<int>(right.shape(1));
    Matrix result = xt::zeros<double>({m, n});
    if (m && k && n)
    {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1., left.data(), k, right.data(), n, 0.,
                    result.data(), n);
    }
    return result;
}

void scatter(Tensor& t, int i, int j, int a, int b, double value)
{
    t(i, j, a, b) = t(j, i, b, a) = value;
    t(j, i, a, b) = t(i, j, b, a) = -value;
}
} // namespace

// Setup-only state. The operator retains just A, B, the two C interactions
// and the permutations needed by a matrix-vector product.
class Uadc3Ip::Expansion
{
  public:
    Expansion(const SpinOrbitalIntegrals& integrals, int occupied, const Vector& energies);
    void ladders(int s, Matrix& interaction);
    void particle_hole(int s, Matrix& interaction);
    void finish_holes();
    void pack(Uadc3Ip& op, int s) const;

  private:
    [[nodiscard]] int spin(int i) const { return g.orbital(i).spin; }
    const SpinOrbitalIntegrals& g;
    const Vector& e;
    int o, v;
    std::array<Pairs, 3> hh, vv, ph, ov, oo;
    Tensor t = xt::zeros<double>({o, o, v, v});
    Tensor u = xt::zeros<double>({o, o, v, v});
    Tensor bare = xt::zeros<double>({o, o, v, v});
    Tensor bmat = xt::zeros<double>({o, v, o, o});
    Matrix singles = xt::zeros<double>({o, v});
    Matrix h = xt::zeros<double>({o, o});
};

Uadc3Ip::Expansion::Expansion(const SpinOrbitalIntegrals& integrals, int occupied, const Vector& energies)
    : g(integrals), e(energies), o(occupied), v(static_cast<int>(e.size()) - o)
{
    for (int i = 0; i < o; ++i)
    {
        for (int j = 0; j < o; ++j)
        {
            if (i > j)
            {
                hh[spin(i) + spin(j)].emplace_back(i, j);
            }
            oo[1 + spin(i) - spin(j)].emplace_back(i, j);
        }
        for (int a = 0; a < v; ++a)
        {
            ov[spin(i) + spin(o + a)].emplace_back(i, a);
            ph[1 + spin(o + a) - spin(i)].emplace_back(i, a);
            if (spin(i) == spin(o + a))
            {
                mp_denominator(e[i], e[i], e[o + a], e[o + a]);
            }
        }
    }
    for (int a = 0; a < v; ++a)
    {
        for (int b = 0; b < a; ++b)
        {
            vv[spin(o + a) + spin(o + b)].emplace_back(a, b);
        }
    }
}

// Unique pairs absorb the 1/2 factors of both ladders. With L = g_hh T,
// the occupied-pair part of the third-order hole block is sym(L T^T)/4.
void Uadc3Ip::Expansion::ladders(int s, Matrix& interaction)
{
    const auto& holes = hh[s];
    const auto& particles = vv[s];
    const auto& mixed = ov[s];
    const auto nh = holes.size();
    const auto np = particles.size();
    const auto nm = mixed.size();

    interaction.resize({nh, nh});
    if (!nh)
    {
        return;
    }
    Matrix amplitudes = Matrix::from_shape({nh, np});
    for (std::size_t p = 0; p < nh; ++p)
    {
        auto [i, j] = holes[p];
        for (std::size_t q = 0; q < nh; ++q)
        {
            interaction(p, q) = g(i, j, holes[q].first, holes[q].second);
        }
        for (std::size_t q = 0; q < np; ++q)
        {
            auto [a, b] = particles[q];
            const double element = g(i, j, o + a, o + b);
            amplitudes(p, q) = element / mp_denominator(e[i], e[j], e[o + a], e[o + b]);
            scatter(t, i, j, a, b, amplitudes(p, q));
            scatter(bare, i, j, a, b, element);
        }
    }
    Matrix ladder = product(interaction, amplitudes);
    Matrix pp = Matrix::from_shape({np, np});
    for (std::size_t p = 0; p < np; ++p)
    {
        for (std::size_t q = 0; q < np; ++q)
        {
            pp(p, q) =
                g(o + particles[p].first, o + particles[p].second, o + particles[q].first, o + particles[q].second);
        }
    }
    Matrix particle = product(amplitudes, pp);
    Matrix vertex = Matrix::from_shape({np, nm});
    for (std::size_t p = 0; p < np; ++p)
    {
        for (std::size_t q = 0; q < nm; ++q)
        {
            vertex(p, q) = g(o + mixed[q].second, mixed[q].first, o + particles[p].first, o + particles[p].second);
        }
    }
    const auto y = product(amplitudes, vertex);
    // For each hole pair expand both orientations of L_ab, and keep the bare
    // coupling G_kb = <ij||bk> for the singles contraction. Entries outside
    // this spin block stay zero across all pairs.
    Matrix expanded = xt::zeros<double>({v, v});
    Matrix coupling = xt::zeros<double>({o, v});
    for (std::size_t p = 0; p < nh; ++p)
    {
        auto [i, j] = holes[p];
        for (std::size_t q = 0; q < np; ++q)
        {
            auto [a, b] = particles[q];
            scatter(u, i, j, a, b, ladder(p, q) + particle(p, q));
            expanded(a, b) = ladder(p, q);
            expanded(b, a) = -ladder(p, q);
        }
        for (std::size_t q = 0; q < nm; ++q)
        {
            auto [k, a] = mixed[q];
            coupling(k, a) = g(i, j, o + a, k);
            bmat(k, a, i, j) = coupling(k, a) + y(p, q);
            bmat(k, a, j, i) = -bmat(k, a, i, j);
            if (k == j)
            {
                singles(i, a) += y(p, q);
            }
            if (k == i)
            {
                singles(j, a) -= y(p, q);
            }
        }
        if (np)
        {
            // Singles += G T_ij^T. For h, read contiguous T_jk = -T_kj
            // and halve the weight again since L now includes both ab and ba.
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, o, v, v, 1., coupling.data(), v, &t(i, j, 0, 0), v, 1.,
                        singles.data(), v);
            cblas_dgemv(CblasRowMajor, CblasNoTrans, o, v * v, -.25, &t(j, 0, 0, 0), v * v, expanded.data(), 1, 1.,
                        &h(i, 0), 1);
            cblas_dgemv(CblasRowMajor, CblasNoTrans, o, v * v, .25, &t(i, 0, 0, 0), v * v, expanded.data(), 1, 1.,
                        &h(j, 0), 1);
        }
    }
}

// K_jb,kc = <kb||cj>. X_ia,jb = T_ikac K_jb,kc contributes both
// Pij Pab X to U and -X_li,df T_jl,df / 2 to the unsymmetrized hole block.
void Uadc3Ip::Expansion::particle_hole(int s, Matrix& interaction)
{

    const auto& pairs = ph[s];
    interaction.resize({pairs.size(), pairs.size()});
    for (std::size_t p = 0; p < pairs.size(); ++p)
    {
        auto [j, b] = pairs[p];
        for (std::size_t q = 0; q < pairs.size(); ++q)
        {
            auto [l, c] = pairs[q];
            interaction(p, q) = g(l, o + b, o + c, j);
        }
    }
    const auto& rows = ph[2 - s];
    Matrix panel = Matrix::from_shape({rows.size(), pairs.size()});
    for (std::size_t p = 0; p < rows.size(); ++p)
    {
        auto [i, a] = rows[p];
        for (std::size_t q = 0; q < pairs.size(); ++q)
        {
            panel(p, q) = t(i, pairs[q].first, a, pairs[q].second);
        }
    }
    const auto x = product(panel, interaction);
    for (std::size_t p = 0; p < rows.size(); ++p)
    {
        auto [i, a] = rows[p];
        for (std::size_t q = 0; q < pairs.size(); ++q)
        {
            auto [j, b] = pairs[q];
            const double value = x(p, q);
            u(i, j, a, b) += value;
            u(j, i, b, a) += value;
            u(j, i, a, b) -= value;
            u(i, j, b, a) -= value;
            for (int l = 0; l < o; ++l)
            {
                h(j, l) -= .5 * value * t(l, i, a, b);
            }
        }
    }

    // B_i,ajk also contains Pjk sum_lb T_jlab <li||bk>.
    Matrix vertex = Matrix::from_shape({pairs.size(), oo[s].size()});
    for (std::size_t p = 0; p < pairs.size(); ++p)
    {
        auto [l, b] = pairs[p];
        for (std::size_t q = 0; q < oo[s].size(); ++q)
        {
            vertex(p, q) = g(l, oo[s][q].first, o + b, oo[s][q].second);
        }
    }
    const auto z = product(panel, vertex);
    for (std::size_t p = 0; p < rows.size(); ++p)
    {
        auto [j, a] = rows[p];
        for (std::size_t q = 0; q < oo[s].size(); ++q)
        {
            auto [i, l] = oo[s][q];
            bmat(i, a, j, l) += z(p, q);
            bmat(i, a, l, j) -= z(p, q);
        }
    }
}

void Uadc3Ip::Expansion::finish_holes()
{
    // A = eps + sym(h) + density corrections. Form both MP2 density
    // matrices from the same occupied-first amplitude slab without permuting it.
    Matrix dh = Matrix::from_shape(std::array{o, o});
    Matrix dp = Matrix::from_shape(std::array{v, v});
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, o, o, o * v * v, .5, t.data(), o * v * v, t.data(), o * v * v,
                0., dh.data(), o);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, v, v, o * o * v, .5, t.data(), v, t.data(), v, 0., dp.data(),
                v);
    for (const auto& [i, a] : ph[1])
    {
        singles(i, a) /= e[i] - e[o + a];
    }
    for (int s = 0; s < 3; ++s)
    {
        for (const auto& [i, j] : hh[s])
        {
            for (const auto& [a, b] : vv[s])
            {
                const double value = t(i, j, a, b) + u(i, j, a, b) / mp_denominator(e[i], e[j], e[o + a], e[o + b]);
                scatter(u, i, j, a, b, value);
            }
        }
    }
    const int width = o * v * v;
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, o, o, width, .25, u.data(), width, bare.data(), width, 1.,
                h.data(), o);
    for (const auto& [i, j] : oo[1])
    {
        for (const auto& [l, a] : ph[1])
        {
            h(i, j) += singles(l, a) * g(i, l, j, o + a);
        }
    }

    // Only the two density matrices are still needed from the doubles.
    t = Tensor{};
    u = Tensor{};
    bare = Tensor{};
    for (const auto& [i, j] : oo[1])
    {
        double correction = 0.;
        for (const auto& [l, m] : oo[1])
        {
            correction -= dh(l, m) * g(i, l, j, m);
        }
        for (int a = 0; a < v; ++a)
        {
            for (int b = 0; b < v; ++b)
            {
                correction += dp(a, b) * g(i, o + a, j, o + b);
            }
        }
        h(i, j) += .5 * correction;
    }
}

void Uadc3Ip::Expansion::pack(Uadc3Ip& op, int s) const
{
    // Store the signed operator, with j>k for both like and unlike holes.
    // The two orientations of a hole pair have opposite signs on expansion.
    auto& sector = op.sectors_[s];
    std::vector<int> occupied;
    for (int i = 0; i < o; ++i)
    {
        if (spin(i) == s)
        {
            occupied.push_back(i);
        }
    }
    const auto n = occupied.size();
    sector.holes.resize({n, n});
    for (std::size_t p = 0; p < n; ++p)
    {
        const int i = occupied[p];
        for (std::size_t q = 0; q < n; ++q)
        {
            const int j = occupied[q];
            const double value = (i == j ? e[i] : 0.) + h(i, j) + h(j, i);
            sector.holes(p, q) = -value;
        }
        sector.diagonal.push_back(sector.holes(p, p));
    }
    xt::xtensor<int, 3> index = xt::zeros<int>({v, o, o});
    for (int r = 0; r < 3; ++r)
    {
        auto& offsets = op.hh_[r].index[s];
        for (const auto& [j, k] : hh[r])
        {
            for (int a = 0; a < v; ++a)
            {
                if (r - spin(o + a) == s)
                {
                    sector.diagonal.push_back(e[o + a] - e[j] - e[k]);
                    const int pos = op.dimension(s);
                    index(a, j, k) = pos;
                    index(a, k, j) = -pos;
                    offsets.push_back(pos);
                }
            }
        }
    }
    sector.coupling.resize({n, sector.diagonal.size() - n});
    for (int r = 0; r < 3; ++r)
    {
        for (const auto& [j, k] : hh[r])
        {
            for (int a = 0; a < v; ++a)
            {
                if (index(a, j, k))
                {
                    for (std::size_t p = 0; p < n; ++p)
                    {
                        sector.coupling(p, index(a, j, k) - 1 - n) = -bmat(occupied[p], a, j, k);
                    }
                }
            }
        }
        auto& offsets = op.ph_[r].index[s];
        for (const auto& [j, a] : ph[r])
        {
            for (int k = 0; k < o; ++k)
            {
                if (spin(k) == s + r - 1)
                {
                    offsets.push_back(index(a, j, k));
                }
            }
        }
    }
}

Uadc3Ip::Uadc3Ip(const SpinOrbitalIntegrals& g, int o, const Vector& e)
{
    Expansion expansion(g, o, e);
    for (int s = 0; s < 3; ++s)
    {
        expansion.ladders(s, hh_[s].interaction);
    }
    for (int s = 0; s < 3; ++s)
    {
        expansion.particle_hole(s, ph_[s].interaction);
    }
    expansion.finish_holes();
    std::size_t workspace = 0;
    for (int s = 0; s < 2; ++s)
    {
        expansion.pack(*this, s);
        for (const auto* group : {&hh_, &ph_})
        {
            for (const auto& panel : *group)
            {
                workspace = std::max(workspace, panel.index[s].size());
            }
        }
    }
    input_.resize(workspace);
    output_.resize(workspace);
}

Uadc3Ip::Vector Uadc3Ip::apply(int spin, const Vector& x) const
{
    const auto& sector = sectors_.at(spin);
    if (x.size() != sector.diagonal.size())
    {
        throw std::invalid_argument("IP-ADC(3) vector has wrong dimension");
    }
    const int n = static_cast<int>(sector.holes.shape(0));
    const int m = dimension(spin) - n;
    Vector y(x.size());
    if (n)
    {
        cblas_dgemv(CblasRowMajor, CblasNoTrans, n, n, 1., sector.holes.data(), n, x.data(), 1, 0., y.data(), 1);
    }
    if (!m)
    {
        return y;
    }
    cblas_dgemv(CblasRowMajor, CblasNoTrans, n, m, 1., sector.coupling.data(), m, x.data() + n, 1, 1., y.data(), 1);
    cblas_dgemv(CblasRowMajor, CblasTrans, n, m, 1., sector.coupling.data(), m, x.data(), 1, 0., y.data() + n, 1);
    for (int i = n; i < n + m; ++i)
    {
        y[i] += sector.diagonal[i] * x[i];
    }

    // C-D = hole-hole + Pjk particle-hole. Contract all spectator columns
    // together. Signed scatter implements Pjk without a second GEMM.
    for (const auto* group : {&hh_, &ph_})
    {
        for (const auto& panel : *group)
        {
            const auto& offsets = panel.index[spin];
            if (offsets.empty())
            {
                continue;
            }
            const int rows = static_cast<int>(panel.interaction.shape(0));
            const int cols = static_cast<int>(offsets.size() / rows);
            for (std::size_t i = 0; i < offsets.size(); ++i)
            {
                const int pos = offsets[i];
                input_[i] = pos > 0 ? x[pos - 1] : (pos < 0 ? -x[-pos - 1] : 0.);
            }
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, cols, rows, 1., panel.interaction.data(), rows,
                        input_.data(), cols, 0., output_.data(), cols);
            for (std::size_t i = 0; i < offsets.size(); ++i)
            {
                const int pos = offsets[i];
                if (pos > 0)
                {
                    y[pos - 1] += output_[i];
                }
                if (pos < 0)
                {
                    y[-pos - 1] -= output_[i];
                }
            }
        }
    }
    return y;
}

UIPADC3Result Uadc3Ip::solve(int count) const
{
    if (count < 1 || count > dimension(0) + dimension(1))
    {
        throw std::invalid_argument("IP-ADC(3): n_states outside the removal space");
    }
    std::array<UIPADC3Result, 2> roots;
    for (int s = 0; s < 2; ++s)
    {
        if (dimension(s))
        {
            roots[s] = charged_davidson<UIPADC3Result, true>(
                sectors_[s].diagonal, std::min(count, dimension(s)), [this, s](const Vector& x) { return apply(s, x); },
                static_cast<int>(sectors_[s].holes.shape(0)));
        }
    }
    UIPADC3Result result;
    std::array<std::size_t, 2> next{};
    for (int i = 0; i < count; ++i)
    {
        const auto& a = roots[0].energy_ev;
        const auto& b = roots[1].energy_ev;
        const int s = next[0] == a.size() || (next[1] < b.size() && b[next[1]] < a[next[0]]) ? 1 : 0;
        const auto k = next[s]++;
        result.energy_ev.push_back(roots[s].energy_ev[k]);
        result.removed_spin.emplace_back(s == 0 ? "alpha" : "beta");
        result.residual_norm_ha.push_back(roots[s].residual_norm_ha[k]);
    }
    return result;
}
} // namespace ATV::cpu::scf::internal
