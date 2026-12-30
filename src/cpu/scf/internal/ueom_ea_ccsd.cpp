/// @brief Right electron attachment, Nooijen and Bartlett, JCP 102, 3629 (1995), Eqs. 30–31.
#include "atomiverse/cpu/scf/internal/ueom_ea_ccsd.h"
#include "atomiverse/cpu/scf/internal/charged_davidson.h"
#include <cblas.h>

namespace ATV::cpu::scf::internal
{
UeomEa::Sector UeomEa::sector(const CCSDSolution& s, bool beta)
{
    Sector entries;
    const int begin = beta ? s.n_vir_a : 0;
    const int end = beta ? s.nv : s.n_vir_a;
    for (int a = begin; a < end; ++a)
        entries.push_back({-1, a, -1});
    for (int j = 0; j < s.no; ++j)
    {
        const bool hole_beta = j >= s.n_alpha;
        for (int a = begin; a < end; ++a)
        {
            const int stop = beta == hole_beta ? a : (hole_beta ? s.nv : s.n_vir_a);
            for (int b = hole_beta ? s.n_vir_a : 0; b < stop; ++b)
                entries.push_back({j, a, b});
        }
    }
    return entries;
}

void UeomEa::check_count(const CCSDSolution& s, int roots)
{
    if (s.no == 0 || s.nv == 0)
        throw std::invalid_argument("Unrestricted EOM-EA requires occupied and virtual orbitals");
    const long long a = s.n_vir_a;
    const long long b = s.n_vir_b;
    const auto dimension = s.nv + s.n_alpha * a * (a - 1) / 2 + s.n_beta * b * (b - 1) / 2 + s.no * a * b;
    if (roots < 1 || roots > dimension)
        throw std::invalid_argument("Invalid unrestricted EOM-EA root count");
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): explicit index permutations of the transformed Hamiltonian
UeomEa::UeomEa(const UccsdCycle& cycle)
    : s_(cycle.solution), fov_(cycle.trivial ? s_.fov : cycle.Fme), foo_(cycle.trivial ? s_.foo : cycle.Foo),
      fvv_(cycle.trivial ? s_.fvv : cycle.Fvv), wvvvv_(s_.vvvv)
{
    const auto& s = s_;
    const int o = s.no;
    const int v = s.nv;
    const int ov = o * v;
    const int vv = v * v;
    ring_.resize(s.ovov.shape());     // [jb,me] = W_mbej
    coupling_.resize(s.ovvv.shape()); // [ie,ab] = W_abei
    if (cycle.trivial)
    {
        ring_ = -s.ovov;
        coupling_ = -s.ovvv;
        return;
    }
    // Ground-state ladders omit sectors without hole pairs and can put the
    // quadratic term on either side. Form the singles dressing once here
    // for every particle pair, then add the full tau contribution below.
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, v, v * vv, o, 1., s.t1.data(), v, s.ovvv.data(), v * vv, 0.,
                wvvvv_.data(), v * vv);
    for (int a = 0; a < v; ++a)
    {
        for (int b = 0; b <= a; ++b)
        {
            for (int e = 0; e < v; ++e)
            {
                for (int f = 0; f < v; ++f)
                {
                    const double w = s.vvvv(a, b, e, f) - wvvvv_(a, b, e, f) + wvvvv_(b, a, e, f);
                    wvvvv_(a, b, e, f) = w;
                    wvvvv_(b, a, e, f) = -w;
                }
            }
        }
    }
    // Restore the orbital diagonals and complete the Fov dressing.
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, o, o, v, 0.5, fov_.data(), v, s.t1.data(), v, 1., foo_.data(),
                o);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, v, v, o, -0.5, s.t1.data(), v, fov_.data(), v, 1., fvv_.data(),
                v);
    for (int i = 0; i < o; ++i)
        foo_(i, i) += s.eps_so[i];
    for (int a = 0; a < v; ++a)
        fvv_(a, a) += s.eps_so[o + a];
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, vv, vv, o * o, 0.5, cycle.tau.data(), vv, s.oovv.data(), vv,
                1., wvvvv_.data(), vv);

    // Q(me,ib) = G(mn,ef) t(ni,bf). Reuse it in both W_mbei and W_abei
    // to keep setup at sixth order, including the t1 t2 G term.
    xt::xtensor<double, 4> pairs(s.ovov.shape());
    xt::xtensor<double, 4> q(s.ovov.shape());
    xt::xtensor<double, 4> interaction(s.ovov.shape());
    for (int n = 0; n < o; ++n)
    {
        for (int f = 0; f < v; ++f)
        {
            for (int i = 0; i < o; ++i)
            {
                for (int b = 0; b < v; ++b)
                {
                    pairs(n, f, i, b) = s.t2(n, i, b, f);
                    interaction(n, f, i, b) = s.oovv(n, i, f, b);
                }
            }
        }
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, ov, ov, ov, 1., interaction.data(), ov, pairs.data(), ov, 0.,
                q.data(), ov);
    for (int m = 0; m < o; ++m)
    {
        for (int e = 0; e < v; ++e)
        {
            for (int i = 0; i < o; ++i)
            {
                for (int b = 0; b < v; ++b)
                    q(m, e, i, b) += s.ovov(m, b, i, e);
            }
        }
    }

    // [be,mf] [mf,ia] supplies the ovvv t2 exchange term.
    xt::xtensor<double, 4> integrals({s.t1.shape(1), s.t1.shape(1), s.t1.shape(0), s.t1.shape(1)});
    for (int b = 0; b < v; ++b)
    {
        for (int e = 0; e < v; ++e)
        {
            for (int m = 0; m < o; ++m)
            {
                for (int f = 0; f < v; ++f)
                    integrals(b, e, m, f) = s.ovvv(m, b, e, f);
            }
        }
    }
    xt::xtensor<double, 4> exchange(integrals.shape());
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, vv, ov, ov, 1., integrals.data(), ov, pairs.data(), ov, 0.,
                exchange.data(), ov);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, ov, vv, o * o, -0.5, s.ooov.data(), ov, cycle.tau.data(), vv,
                0., coupling_.data(), vv);
    for (int i = 0; i < o; ++i)
    {
        for (int e = 0; e < v; ++e)
        {
            for (int a = 0; a < v; ++a)
            {
                for (int b = 0; b < v; ++b)
                {
                    double w = coupling_(i, e, a, b) - s.ovvv(i, e, a, b) - exchange(b, e, i, a) + exchange(a, e, i, b);
                    for (int m = 0; m < o; ++m)
                        w += s.t1(m, a) * q(m, e, i, b) - s.t1(m, b) * q(m, e, i, a) - fov_(m, e) * s.t2(m, i, a, b);
                    for (int f = 0; f < v; ++f)
                        w += wvvvv_(a, b, e, f) * s.t1(i, f);
                    coupling_(i, e, a, b) = w;
                }
            }
        }
    }
    xt::xtensor<double, 4> contraction({s.t1.shape(0), s.t1.shape(0), s.t1.shape(1), s.t1.shape(0)});
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, o * o * v, o, v, 1., s.oovv.data(), v, s.t1.data(), v, 0.,
                contraction.data(), o);
    for (int i = 0; i < o; ++i)
    {
        for (int b = 0; b < v; ++b)
        {
            for (int m = 0; m < o; ++m)
            {
                for (int e = 0; e < v; ++e)
                {
                    double w = -q(m, e, i, b);
                    for (int f = 0; f < v; ++f)
                        w += s.t1(i, f) * s.ovvv(m, b, e, f);
                    for (int n = 0; n < o; ++n)
                        w += s.t1(n, b) * (s.ooov(m, n, i, e) - contraction(m, n, e, i));
                    ring_(i, b, m, e) = w;
                }
            }
        }
    }
}

UeomEa::Vector UeomEa::diagonal(const Sector& space) const
{
    Vector d;
    d.reserve(space.size());
    for (auto [j, a, b] : space)
    {
        double value = fvv_(a, a);
        if (j >= 0)
        {
            value += fvv_(b, b) - foo_(j, j) + ring_(j, b, j, b) + ring_(j, a, j, a) + wvvvv_(a, b, a, b);
            for (int k = 0; k < s_.no; ++k)
                value -= s_.oovv(k, j, a, b) * s_.t2(k, j, a, b);
        }
        d.push_back(value);
    }
    return d;
}

UeomEa::Vector UeomEa::apply(const Sector& space, const Vector& x) const
{
    if (x.size() != space.size())
        throw std::invalid_argument("Invalid unrestricted EOM-EA trial dimension");
    const int o = s_.no;
    const int v = s_.nv;
    const int ov = o * v;
    const int vv = v * v;
    const auto offset = [v](std::size_t j, int a, int b) { return (j * v + a) * v + b; };
    Vector r1(v);
    Vector r2(static_cast<size_t>(ov) * v);
    Vector y1(v);
    Vector y2(r2.size());
    Vector tmp(r2.size());
    Vector z(o);
    for (size_t p = 0; p < space.size(); ++p)
    {
        const auto [j, a, b] = space[p];
        if (j < 0)
        {
            r1[a] = x[p];
        }
        else
        {
            r2[offset(j, a, b)] = x[p];
            r2[offset(j, b, a)] = -x[p];
        }
    }
    // z_k = 1/2 G_klcd r_lcd enters both the dressed W_alcd and the
    // disconnected subtraction in the double block.
    cblas_dgemv(CblasRowMajor, CblasNoTrans, o, ov * v, 0.5, s_.oovv.data(), ov * v, r2.data(), 1, 0., z.data(), 1);
    cblas_dgemv(CblasRowMajor, CblasNoTrans, v, v, 1., fvv_.data(), v, r1.data(), 1, 0., y1.data(), 1);
    cblas_dgemv(CblasRowMajor, CblasTrans, o, v, -1., s_.t1.data(), v, z.data(), 1, 1., y1.data(), 1);
    for (std::ptrdiff_t l = 0; l < o; ++l)
    {
        cblas_dgemv(CblasRowMajor, CblasNoTrans, v, v, 1., r2.data() + l * vv, v, fov_.data() + l * v, 1, 1., y1.data(),
                    1);
        cblas_dgemv(CblasRowMajor, CblasNoTrans, v, vv, -0.5, s_.ovvv.data() + l * v * vv, vv, r2.data() + l * vv, 1,
                    1., y1.data(), 1);
        cblas_dgemv(CblasRowMajor, CblasTrans, v, vv, 1., coupling_.data() + l * v * vv, vv, r1.data(), 1, 0.,
                    y2.data() + l * vv, 1);
    }
    cblas_dgemv(CblasRowMajor, CblasTrans, o, ov * v, -1., s_.t2.data(), ov * v, z.data(), 1, 1., y2.data(), 1);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, o, vv, vv, 0.5, r2.data(), vv, wvvvv_.data(), vv, 1.,
                y2.data(), vv);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, o, vv, o, -1., foo_.data(), o, r2.data(), vv, 1., y2.data(),
                vv);
    // tmp[j,b,a] uses r[j,b,c] = -r[j,c,b]. Apply P(ab) when packing.
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ov, v, v, -1., r2.data(), v, fvv_.data(), v, 0., tmp.data(),
                v);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, ov, v, ov, -1., ring_.data(), ov, r2.data(), v, 1.,
                tmp.data(), v);
    Vector y;
    y.reserve(space.size());
    for (auto [j, a, b] : space)
        y.push_back(j < 0 ? y1[a] : y2[offset(j, a, b)] + tmp[offset(j, b, a)] - tmp[offset(j, a, b)]);
    return y;
}

EOMEACCSDResult UeomEa::solve(int roots) const
{
    check_count(s_, roots);
    std::vector<std::pair<double, double>> states;
    for (bool beta : {false, true})
    {
        const auto space = sector(s_, beta);
        if (space.empty())
            continue;
        const auto result =
            charged_davidson<EOMEACCSDResult>(diagonal(space), std::min(roots, static_cast<int>(space.size())),
                                              [&](const Vector& x) { return apply(space, x); });
        for (size_t k = 0; k < result.energy_ev.size(); ++k)
            states.emplace_back(result.energy_ev[k], result.residual_norm_ha[k]);
    }
    std::ranges::stable_sort(states, {}, &std::pair<double, double>::first);
    EOMEACCSDResult result;
    for (int i = 0; i < roots; ++i)
    {
        if (!(states[i].second < 1e-9))
            throw std::runtime_error("Unrestricted EOM-EA right residual did not converge");
        result.energy_ev.push_back(states[i].first);
        result.residual_norm_ha.push_back(states[i].second);
    }
    result.converged = true;
    return result;
}
} // namespace ATV::cpu::scf::internal
