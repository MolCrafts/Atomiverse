#include "atomiverse/cpu/scf/internal/uadc3.h"
#include "atomiverse/cpu/scf/internal/spin_orbital_integrals.h"
#include <algorithm>
#include <cblas.h>
#include <limits>
#include <map>

namespace ATV::cpu::scf::internal
{
// Schirmer, Phys. Rev. A 26, 2395 (1982). Normal order about the UHF
// determinant, treating a hole creator as an electron annihilator. Write
// V = g(4,0) + U(3,1) + W(2,2) + adjoints of g and U. Each pair is
// stored once. Its two signed spin counts determine the only compatible
// column block of W (equal counts) and of a four-form (opposite counts).
NeutralADC3::NeutralADC3(const SpinOrbitalIntegrals& eri, const Vector& energies, int occupied)
    : n_(static_cast<int>(energies.size()))
{
    if (occupied < 0 || occupied > n_ || n_ < 2 || n_ > std::numeric_limits<int>::max() / n_)
    {
        throw std::invalid_argument("ADC(3) orbital dimensions out of range");
    }
    std::vector<int> charges(n_);
    for (int p = 0; p < n_; ++p)
    {
        charges[p] = (p < occupied ? -1 : 1) * (eri.orbital(p).spin == 0 ? 1 : 4);
    }
    index_pairs(charges, energies);
    interactions(eri, charges, occupied);
    amplitudes(eri, charges);
}

void NeutralADC3::index_pairs(const std::vector<int>& charges, const Vector& energies)
{
    std::map<int, std::vector<Pair>> groups;
    for (int p = 0; p < n_; ++p)
    {
        for (int q = p + 1; q < n_; ++q)
        {
            groups[charges[p] + charges[q]].push_back({p, q});
        }
    }
    single_ = groups[0];
    if (single_.empty())
    {
        throw std::invalid_argument("ADC(3) requires an occupied-virtual pair");
    }
    index_ = xt::zeros<int>({n_, n_});
    std::map<int, int> starts;
    for (const auto& [key, group] : groups)
    {
        starts[key] = static_cast<int>(pairs_.size());
        for (auto [p, q] : group)
        {
            index_(p, q) = index_(q, p) = static_cast<int>(pairs_.size());
            pairs_.push_back({p, q});
        }
    }
    std::vector<std::size_t> offset(pairs_.size());
    for (const auto& [key, group] : groups)
    {
        if (groups.contains(-key))
        {
            blocks_.push_back({starts.at(key), static_cast<int>(group.size()), starts.at(-key),
                               static_cast<int>(groups.at(-key).size()), workspace_});
            for (auto [p, q] : group)
            {
                offset[index_(p, q)] = workspace_;
                workspace_ += groups.at(-key).size();
            }
        }
    }
    for (auto [i, a] : single_)
    {
        gaps_.push_back(-0.5 * mp_denominator(energies[i], energies[i], energies[a], energies[a]));
    }
    for (int spin = 0; spin <= 2; ++spin)
    {
        const int key = 2 + 3 * spin;
        for (auto [i, j] : groups[-key])
        {
            for (auto [a, b] : groups[key])
            {
                if (gaps_.size() >= std::numeric_limits<int>::max())
                {
                    throw std::overflow_error("ADC(3) space too large");
                }
                double_.push_back({i, j, a, b});
                const auto pos = [&](int p, int q, int r, int s) {
                    return offset[index_(p, q)] + (index_(r, s) - starts.at(charges[r] + charges[s]));
                };
                pair_rows_.push_back({pos(i, j, a, b), pos(a, b, i, j), pos(i, a, j, b), pos(j, b, i, a),
                                      pos(i, b, j, a), pos(j, a, i, b)});
                gaps_.push_back(-mp_denominator(energies[i], energies[j], energies[a], energies[b]));
            }
        }
    }
}

void NeutralADC3::interactions(const SpinOrbitalIntegrals& eri, const std::vector<int>& charge, int occupied)
{
    const int m = static_cast<int>(pairs_.size());
    w_ = xt::zeros<double>({m, m});
    u_ = xt::zeros<double>({n_ * n_, m});
    for (int x = 0; x < m; ++x)
    {
        const auto [p, q] = pairs_[x];
        for (int y = 0; y < m; ++y)
        {
            const auto [r, s] = pairs_[y];
            if (charge[p] + charge[q] != charge[r] + charge[s])
            {
                continue;
            }
            if (q < occupied || p >= occupied)
            {
                w_(x, y) = eri(p, q, r, s);
            }
            else
            {
                w_(x, y) = -eri(q, r, s, p);
            }
        }
        for (int r = 0; r < p; ++r)
        {
            for (int s = 0; s < n_; ++s)
            {
                if (charge[r] + charge[p] + charge[q] != charge[s])
                {
                    continue;
                }
                const double v = p < occupied ? eri(q, s, p, r) : eri(p, q, s, r);
                u_(r * n_ + s, x) = v;
                u_(p * n_ + s, index_(r, q)) = -v;
                u_(q * n_ + s, index_(r, p)) = v;
            }
        }
    }
}

void NeutralADC3::amplitudes(const SpinOrbitalIntegrals& eri, const std::vector<int>& charges)
{
    const int m = static_cast<int>(pairs_.size());
    Vector g(double_.size());
    Vector t(g.size());
    Vector t2(g.size());
    for (std::size_t j = 0; j < g.size(); ++j)
    {
        const auto [p, q, r, s] = double_[j];
        g[j] = eri(r, s, q, p);
        t[j] = -g[j] / gaps_[singles() + j];
    }
    const auto first_order = expand(t.data());
    Matrix wt = xt::zeros<double>({m, m});
    ladders(t.data(), t2.data(), &wt);
    for (std::size_t j = 0; j < g.size(); ++j)
    {
        t2[j] = t[j] - t2[j] / gaps_[singles() + j];
    }

    // The second-order singles amplitude is -B(1)^T t / gap.
    Matrix u1 = xt::zeros<double>({n_, n_});
    for (int j = 0; j < singles(); ++j)
    {
        const auto [r, s] = single_[j];
        double value = 0;
        for (int a = 0; a < n_; ++a)
        {
            for (auto [b, c] : pairs_)
            {
                value += (triple(u_, a, b, c, r) * element(first_order, a, b, c, s) -
                          triple(u_, a, b, c, s) * element(first_order, a, b, c, r)) /
                         3;
            }
        }
        u1(r, s) = -value / gaps_[j];
        u1(s, r) = -u1(r, s);
    }
    singles_block(expand(g.data()), first_order, expand(t2.data()), u1, wt, charges);
    // Single contraction of [U†, X] t dresses U. Contract the other
    // two legs once and antisymmetrize the three output creators.
    Matrix ut = xt::zeros<double>({n_ * n_, m});
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n_ * n_, m, m, 1., u_.data(), m, first_order.data(), m, 0.,
                ut.data(), m);
    // Deleting one creator leaves a sorted triple shared by all
    // substitutions of that leg. Its complementary k has either the
    // deleted charge (T) or the opposite charge (dressed U), so a single
    // matrix product can apply both terms. The same layout gives B^T.
    using Triple = std::array<int, 3>;
    std::map<Triple, int> rows;
    for (const auto& d : double_)
    {
        auto& indices = coupling_rows_.emplace_back();
        for (int j = 0; j < 4; ++j)
        {
            Triple abc{};
            std::copy_n(d.begin(), j, abc.begin());
            std::copy(d.begin() + j + 1, d.end(), abc.begin() + j);
            if (rows.size() >= std::numeric_limits<int>::max())
            {
                throw std::overflow_error("ADC(3) contraction exceeds BLAS dimensions");
            }
            const auto it = rows.try_emplace(abc, static_cast<int>(rows.size())).first;
            indices[j] = static_cast<std::size_t>(it->second) * n_ + d[j];
        }
    }
    vertex_ = xt::zeros<double>({static_cast<int>(rows.size()), n_});
    for (const auto& [abc, row] : rows)
    {
        const auto [a, b, c] = abc;
        for (int k = 0; k < n_; ++k)
        {
            vertex_(row, k) = element(first_order, k, a, b, c) + triple(u_, a, b, c, k) + triple(ut, k, b, c, a) +
                              triple(ut, k, c, a, b) + triple(ut, k, a, b, c);
        }
    }
}

double NeutralADC3::element(const Matrix& m, int p, int q, int r, int s) const
{
    if (p == q || r == s)
    {
        return 0.;
    }
    const double value = m(index_(p, q), index_(r, s));
    return (p < q) == (r < s) ? value : -value;
}

double NeutralADC3::triple(const Matrix& m, int p, int q, int r, int s) const
{
    if (q == r)
    {
        return 0.;
    }
    const double value = m(p * n_ + s, index_(q, r));
    return q < r ? value : -value;
}

NeutralADC3::Matrix NeutralADC3::expand(const double* x) const
{
    Matrix out = xt::zeros<double>({pairs_.size(), pairs_.size()});
    for (std::size_t j = 0; j < double_.size(); ++j)
    {
        const auto [p, q, r, s] = double_[j];
        const auto set = [&](int a, int b, int c, int d, double v) {
            const int i = index_(a, b);
            const int k = index_(c, d);
            out(i, k) = out(k, i) = v;
        };
        set(p, q, r, s, x[j]);
        set(p, r, q, s, -x[j]);
        set(p, s, q, r, x[j]);
    }
    return out;
}

// All particle, hole and particle-hole interactions are the same W acting
// on a chosen pair with the complementary pair held fixed.
void NeutralADC3::ladders(const double* x, double* y, Matrix* intermediate) const
{
    // Only opposite spin-count blocks carry amplitudes. Store those
    // contiguously and reuse the six signed offsets in both directions.
    Vector input(workspace_);
    Vector output(workspace_);
    for (std::size_t j = 0; j < double_.size(); ++j)
    {
        const auto [a, b, c, d, e, f] = pair_rows_[j];
        input[a] = input[b] = input[e] = input[f] = x[j];
        input[c] = input[d] = -x[j];
    }
    const int m = static_cast<int>(pairs_.size());
    for (auto b : blocks_)
    {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, b.size, b.columns, b.size, 1., &w_(b.start, b.start), m,
                    input.data() + b.offset, b.columns, 0., output.data() + b.offset, b.columns);
        if (intermediate != nullptr)
        {
            for (int i = 0; i < b.size; ++i)
            {
                std::copy_n(output.data() + b.offset + static_cast<std::size_t>(i) * b.columns, b.columns,
                            &(*intermediate)(b.start + i, b.opposite));
            }
        }
    }
    for (std::size_t j = 0; j < double_.size(); ++j)
    {
        const auto [a, b, c, d, e, f] = pair_rows_[j];
        y[j] = output[a] + output[b] - output[c] - output[d] + output[e] + output[f];
    }
}

void NeutralADC3::contract_pair_density(const Matrix& density, Matrix& lift, const std::vector<int>& charges, int start)
{
    // F(pr,sq) = sum_kb W(pb,rk) G(bs,kq). All three ordered pairs pr,
    // kb and sq carry the same charge difference. One product per
    // difference supplies both -P(pq)P(rs)F and its one-body trace.
    std::map<int, std::vector<Pair>> transfers;
    for (int p = 0; p < n_; ++p)
    {
        for (int r = 0; r < n_; ++r)
        {
            transfers[charges[p] - charges[r]].push_back({p, r});
        }
    }
    for (const auto& [charge, group] : transfers)
    {
        const int size = static_cast<int>(group.size());
        Matrix left = xt::empty<double>({size, size});
        Matrix right = xt::empty<double>({size, size});
        Matrix product = xt::empty<double>({size, size});
        for (int i = 0; i < size; ++i)
        {
            const auto [p, r] = group[i];
            for (int j = 0; j < size; ++j)
            {
                const auto [k, b] = group[j];
                left(i, j) = element(w_, p, b, r, k);
                right(i, j) = element(density, b, p, k, r);
            }
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, size, size, size, 1., left.data(), size, right.data(),
                    size, 0., product.data(), size);
        for (int i = 0; i < size; ++i)
        {
            const auto [p, r] = group[i];
            for (int j = 0; j < size; ++j)
            {
                const auto [s, q] = group[j];
                const double value = product(i, j);
                if (r == q)
                {
                    // G(bs,kr) = -G(rk,bs). The trace counts both orders of rk.
                    lift(s, p) -= 0.5 * value;
                }
                if (charges[p] + charges[q] == 0)
                {
                    a_(index_(p, q) - start, index_(r, s) - start) += (p < q) == (r < s) ? -value : value;
                }
            }
        }
    }
}

// For pair creators X,Y use <X†[H,Y]> in the normalized ground state.
// Symmetrizing cancels the Fock metric and the G(2) W term against
// G^(-1/2) on the two sides. The g† commutator leaves a pair density
// minus its one-body lift. The remaining [W,Y] has three creators and
// one annihilator. Commuting X† through them leaves the one-, two- and
// three-body densities of t. Factor the last as (W t) t to avoid six
// free indices. Total setup O(n^6) time, O(n^4) storage.
void NeutralADC3::singles_block(const Matrix& g, const Matrix& first_order, const Matrix& amplitudes, const Matrix& u1,
                                const Matrix& wt, const std::vector<int>& charges)
{
    const int m = static_cast<int>(pairs_.size());
    const auto density = [&](const Matrix& left, const Matrix& right) {
        Matrix pair = xt::zeros<double>({m, m});
        Matrix one = xt::zeros<double>({n_, n_});
        for (auto b : blocks_)
        {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, b.size, b.size, b.columns, 1.,
                        &left(b.start, b.opposite), m, &right(b.start, b.opposite), m, 0., &pair(b.start, b.start), m);
        }
        for (int p = 0; p < n_; ++p)
        {
            for (int r = 0; r < n_; ++r)
            {
                for (int j = 0; j < n_; ++j)
                {
                    one(p, r) += element(pair, p, j, r, j) / 3;
                }
            }
        }
        return std::pair{std::move(one), std::move(pair)};
    };
    auto [d, G] = density(first_order, first_order);
    auto [dg, Gg] = density(amplitudes, g);
    Matrix lift = xt::zeros<double>({n_, n_});
    Matrix su = xt::zeros<double>({n_, n_});
    for (int p = 0; p < n_; ++p)
    {
        for (int r = 0; r < n_; ++r)
        {
            lift(p, r) = -dg(p, r);
            for (auto [a, b] : pairs_)
            {
                su(p, r) += triple(u_, r, a, b, p) * u1(a, b);
            }
            for (int b = 0; b < n_; ++b)
            {
                for (int k = 0; k < n_; ++k)
                {
                    lift(p, r) += element(w_, p, b, r, k) * d(b, k);
                }
            }
        }
    }
    // For a neutral pair pq, t(pq,kb) only couples to another single.
    // Antisymmetrize Wt in rs and kb before summing over ordered k < b.
    const int ns = singles();
    const int start = index_(single_.front()[0], single_.front()[1]);
    Matrix crossed = xt::empty<double>({ns, ns});
    for (int j = 0; j < ns; ++j)
    {
        const auto [r, s] = single_[j];
        for (int i = 0; i < ns; ++i)
        {
            const auto [k, b] = single_[i];
            crossed(j, i) =
                element(wt, r, k, s, b) - element(wt, r, b, s, k) - element(wt, s, k, r, b) + element(wt, s, b, r, k);
        }
    }
    a_ = xt::empty<double>({ns, ns});
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ns, ns, ns, -1., &first_order(start, start), m, crossed.data(),
                ns, 0., a_.data(), ns);

    contract_pair_density(G, lift, charges, start);
    const auto commutator = [&](int p, int q, int r, int s) {
        double v = 0.;
        if (q == s)
        {
            v += lift(p, r);
        }
        if (p == s)
        {
            v -= lift(q, r);
        }
        for (int k = 0; k < n_; ++k)
        {
            v -= element(w_, p, q, r, k) * d(s, k);
        }
        return v;
    };
    // B(1)^T (Y wedge t1(2)) and its transpose.
    const auto relaxation = [&](int p, int q, int r, int s) {
        double v = 0.;
        if (q == s)
        {
            v += su(p, r);
        }
        if (q == r)
        {
            v -= su(p, s);
        }
        for (int k = 0; k < n_; ++k)
        {
            v += triple(u_, r, s, k, p) * u1(k, q);
        }
        return v;
    };
    for (int i = 0; i < singles(); ++i)
    {
        const auto [p, q] = single_[i];
        for (int j = 0; j < singles(); ++j)
        {
            const auto [r, s] = single_[j];
            a_(i, j) += element(w_, p, q, r, s) + element(Gg, p, q, r, s) + commutator(p, q, r, s) -
                        commutator(p, q, s, r) + 2 * (relaxation(p, q, r, s) - relaxation(q, p, r, s));
        }
    }
    for (int i = 0; i < singles(); ++i)
    {
        a_(i, i) += gaps_[i];
        gaps_[i] = a_(i, i);
        for (int j = 0; j < i; ++j)
        {
            a_(i, j) = a_(j, i) = 0.5 * (a_(i, j) + a_(j, i));
        }
    }
}

NeutralADC3::Vector NeutralADC3::apply(const Vector& x) const
{
    if (x.size() != gaps_.size())
    {
        throw std::invalid_argument("ADC(3) trial vector dimension mismatch");
    }
    Vector y(x.size());
    const int ns = singles();
    cblas_dgemv(CblasRowMajor, CblasNoTrans, ns, ns, 1., a_.data(), ns, x.data(), 1, 0., y.data(), 1);
    if (double_.empty())
    {
        return y;
    }
    ladders(x.data() + ns, y.data() + ns, nullptr);
    // [U†, X] t with both legs of X contracted is Z_ik c_i a_k t.
    // Accumulate its transpose and the dressed vertex transpose in the
    // same loop, so the packed Euclidean metric needs no multiplicities.
    Matrix trial = xt::zeros<double>({n_, n_});
    Matrix adjoint = trial;
    for (int j = 0; j < ns; ++j)
    {
        const auto [r, s] = single_[j];
        trial(r, s) = x[j];
        trial(s, r) = -x[j];
    }
    for (int j = 0; j < ns; ++j)
    {
        const auto [r, s] = single_[j];
        for (int i = 0; i < n_; ++i)
        {
            for (int k = 0; k < n_; ++k)
            {
                trial(i, k) += triple(u_, k, r, s, i) * x[j];
            }
        }
    }
    Matrix work = xt::zeros<double>(vertex_.shape());
    const int rows = static_cast<int>(vertex_.shape(0));
    for (std::size_t j = 0; j < double_.size(); ++j)
    {
        const auto [a, b, c, d] = coupling_rows_[j];
        work.data()[a] = work.data()[c] = x[ns + j];
        work.data()[b] = work.data()[d] = -x[ns + j];
    }
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n_, n_, rows, 1., work.data(), n_, vertex_.data(), n_, 0.,
                adjoint.data(), n_);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, n_, n_, 1., vertex_.data(), n_, trial.data(), n_, 0.,
                work.data(), n_);
    for (std::size_t j = 0; j < double_.size(); ++j)
    {
        const auto [a, b, c, d] = coupling_rows_[j];
        y[ns + j] += gaps_[ns + j] * x[ns + j] + work.data()[a] - work.data()[b] + work.data()[c] - work.data()[d];
    }
    for (int j = 0; j < ns; ++j)
    {
        const auto [r, s] = single_[j];
        y[j] += adjoint(r, s) - adjoint(s, r);
        for (int i = 0; i < n_; ++i)
        {
            for (int k = 0; k < n_; ++k)
            {
                y[j] += triple(u_, k, r, s, i) * adjoint(i, k);
            }
        }
    }
    return y;
}
} // namespace ATV::cpu::scf::internal
