/// Tu, Wang & Li, JCP 136, 174102 (2012), Eqs. 8-9, spin-orbital form.
#include "atomiverse/cpu/scf/internal/ueom_ip.h"
#include "atomiverse/cpu/scf/internal/charged_davidson.h"
#include <algorithm>
#include <cblas.h>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::scf::internal
{
// One independent orientation for each pair of holes. For mixed spin,
// the first hole has the removed spin and the particle matches the second.
UeomIp::UeomIp(const EomImds& im, int occupied_alpha, int virtual_alpha, Spin removed)
{
    const int no = im.no;
    const int nv = im.nv;
    const int spin = removed == Spin::Alpha ? 0 : 1;
    const int o[] = {0, occupied_alpha, no};
    const int v[] = {0, virtual_alpha, nv};
    const int start = o[spin];
    holes_ = o[spin + 1] - start;
    virtuals_ = v[spin + 1] - v[spin];
    if (occupied_alpha < 0 || occupied_alpha > no || virtual_alpha < 0 || virtual_alpha > nv || holes_ <= 0 || nv <= 0)
    {
        throw std::invalid_argument("Invalid unrestricted IP spin dimensions");
    }

    struct Triple
    {
        int i, j, a;
    };
    std::vector<Triple> triples;
    xt::xtensor<int, 3> index = xt::zeros<int>({no, no, nv});
    for (int p = 0; p < 2; ++p)
    {
        auto& block = pairs_[p];
        block.offset = holes_ + static_cast<int>(triples.size());
        block.particles = v[p + 1] - v[p];
        std::vector<std::pair<int, int>> pairs;
        for (int i = start; i < start + holes_; ++i)
        {
            for (int j = o[p]; j < o[p + 1]; ++j)
            {
                if (p == spin && i <= j)
                {
                    continue;
                }
                pairs.emplace_back(i, j);
                for (int a = v[p]; a < v[p + 1]; ++a)
                {
                    triples.push_back({i, j, a});
                    index(i, j, a) = holes_ + static_cast<int>(triples.size());
                    index(j, i, a) = -index(i, j, a);
                }
            }
        }
        block.count = static_cast<int>(pairs.size());
        block.ladder.resize({pairs.size(), pairs.size()});
        for (size_t x = 0; x < pairs.size(); ++x)
        {
            const auto [i, j] = pairs[x];
            for (size_t y = 0; y < pairs.size(); ++y)
            {
                const auto [m, n] = pairs[y];
                block.ladder(x, y) = im.Woooo(m, n, i, j);
            }
        }
        block.fvv = xt::zeros<double>({block.particles, block.particles});
        for (int a = v[p]; a < v[p + 1]; ++a)
        {
            for (int e = v[p]; e < v[p + 1]; ++e)
            {
                block.fvv(a - v[p], e - v[p]) = im.Fvv(a, e);
            }
        }
    }

    pack_exchange(im, index, occupied_alpha, virtual_alpha, spin);

    const int n = static_cast<int>(triples.size());
    single_ = xt::zeros<double>({holes_, holes_});
    upper_ = xt::zeros<double>({holes_, n});
    lower_ = xt::zeros<double>({n, holes_});
    integral_ = xt::zeros<double>({virtuals_, n});
    doubles_ = xt::zeros<double>({n, virtuals_});
    contracted_.resize(virtuals_);
    for (int i = 0; i < holes_; ++i)
    {
        for (int m = 0; m < holes_; ++m)
        {
            single_(i, m) = -im.Foo(start + m, start + i);
        }
        diagonal_.push_back(single_(i, i));
    }
    // Antisymmetry cancels both factors of 1/2 in sums over hole pairs.
    for (int k = 0; k < n; ++k)
    {
        const auto [i, j, a] = triples[k];
        for (int m = start; m < start + holes_; ++m)
        {
            upper_(m - start, k) = im.Wooov(i, j, m, a) + (j == m ? im.Fov(i, a) : 0.) - (i == m ? im.Fov(j, a) : 0.);
            lower_(k, m - start) = im.Wovoo(m, a, i, j);
        }
        double d = im.Fvv(a, a) - im.Foo(i, i) - im.Foo(j, j) + im.Woooo(i, j, i, j) + im.Wovvo(i, a, a, i) +
                   im.Wovvo(j, a, a, j);
        for (int e = 0; e < virtuals_; ++e)
        {
            integral_(e, k) = im.Woovv(i, j, v[spin] + e, a);
            doubles_(k, e) = im.t2(i, j, a, v[spin] + e);
            d += doubles_(k, e) * integral_(e, k);
        }
        diagonal_.push_back(d);
    }
}

void UeomIp::pack_exchange(const EomImds& im, const xt::xtensor<int, 3>& index, int occupied_alpha, int virtual_alpha,
                           int spin)
{
    const int o[] = {0, occupied_alpha, im.no};
    // With spectator j fixed, W_maei - delta_ae F_mi conserves spin(i)-spin(a).
    // Batch all spectators of that spin into one product per trial vector.
    for (int p = 0; p < 2; ++p)
    {
        auto& block = exchange_[p];
        block.spectators = o[p + 1] - o[p];
        std::vector<std::pair<int, int>> rows;
        for (int i = 0; i < im.no; ++i)
        {
            for (int a = 0; a < im.nv; ++a)
            {
                if (static_cast<int>(i >= occupied_alpha) + p - static_cast<int>(a >= virtual_alpha) == spin)
                {
                    rows.emplace_back(i, a);
                }
            }
        }
        block.width = static_cast<int>(rows.size());
        block.interaction.resize({rows.size(), rows.size()});
        block.input = xt::zeros<double>({block.spectators, block.width});
        block.output.resize(block.input.shape());
        for (int j = o[p]; j < o[p + 1]; ++j)
        {
            for (auto [i, a] : rows)
            {
                block.address.push_back(index(i, j, a));
            }
        }
        for (size_t x = 0; x < rows.size(); ++x)
        {
            const auto [i, a] = rows[x];
            for (size_t y = 0; y < rows.size(); ++y)
            {
                const auto [m, e] = rows[y];
                block.interaction(x, y) = im.Wovvo(m, a, e, i) - (a == e ? im.Foo(m, i) : 0.);
            }
        }
    }
}

UeomIp::Vector UeomIp::apply(const Vector& trial)
{
    if (trial.size() != diagonal_.size())
    {
        throw std::invalid_argument("Wrong unrestricted IP vector dimension");
    }
    Vector sigma(trial.size());
    const int n = static_cast<int>(trial.size()) - holes_;
    const auto* x = trial.data() + holes_;
    auto* y = sigma.data() + holes_;
    cblas_dgemv(CblasRowMajor, CblasNoTrans, holes_, holes_, 1., single_.data(), holes_, trial.data(), 1, 0.,
                sigma.data(), 1);
    if (n == 0)
    {
        return sigma;
    }
    cblas_dgemv(CblasRowMajor, CblasNoTrans, holes_, n, 1., upper_.data(), n, x, 1, 1., sigma.data(), 1);
    cblas_dgemv(CblasRowMajor, CblasNoTrans, n, holes_, 1., lower_.data(), holes_, trial.data(), 1, 0., y, 1);
    // Contract <mn||ef> r_mn^f before applying t_ij^ae.
    if (virtuals_ > 0)
    {
        cblas_dgemv(CblasRowMajor, CblasNoTrans, virtuals_, n, 1., integral_.data(), n, x, 1, 0., contracted_.data(),
                    1);
        cblas_dgemv(CblasRowMajor, CblasNoTrans, n, virtuals_, 1., doubles_.data(), virtuals_, contracted_.data(), 1,
                    1., y, 1);
    }
    for (const auto& block : pairs_)
    {
        const int h = block.count;
        const int a = block.particles;
        if (!h || !a)
        {
            continue;
        }
        const auto* r = trial.data() + block.offset;
        auto* s = sigma.data() + block.offset;
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, h, a, h, 1., block.ladder.data(), h, r, a, 1., s, a);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, h, a, a, 1., r, a, block.fvv.data(), a, 1., s, a);
    }
    for (auto& block : exchange_)
    {
        if (block.address.empty())
        {
            continue;
        }
        for (size_t k = 0; k < block.address.size(); ++k)
        {
            const int t = block.address[k];
            if (t != 0)
            {
                block.input.data()[k] = t > 0 ? trial[t - 1] : -trial[-t - 1];
            }
        }
        const int w = block.width;
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, block.spectators, w, w, 1., block.input.data(), w,
                    block.interaction.data(), w, 0., block.output.data(), w);
        for (size_t k = 0; k < block.address.size(); ++k)
        {
            const int t = block.address[k];
            if (t != 0)
            {
                sigma[std::abs(t) - 1] += t > 0 ? block.output.data()[k] : -block.output.data()[k];
            }
        }
    }
    return sigma;
}

void UeomIp::check_count(const CCSDSolution& s, int roots)
{
    const long long a = s.n_alpha;
    const long long b = s.n_beta;
    const auto dimension = a + b + a * (a - 1) / 2 * s.n_vir_a + b * (b - 1) / 2 * s.n_vir_b + a * b * s.nv;
    if (s.no <= 0 || s.nv <= 0 || roots < 1 || roots > dimension)
    {
        throw std::invalid_argument("Invalid unrestricted IP space or root count");
    }
}

EOMIPCCSDResult UeomIp::solve(const CCSDSolution& s, int roots)
{
    check_count(s, roots);
    const EomImds im(s, EomImds::Sector::Ionization);
    std::vector<std::pair<double, double>> spectrum;
    // Every global top-k root has rank at most k in its own spin sector.
    for (auto spin : {Spin::Alpha, Spin::Beta})
    {
        if ((spin == Spin::Alpha ? s.n_alpha : s.n_beta) == 0)
        {
            continue;
        }
        UeomIp action(im, s.n_alpha, s.n_vir_a, spin);
        const int count = std::min(roots, static_cast<int>(action.diagonal().size()));
        const auto part = charged_davidson<EOMIPCCSDResult>(action.diagonal(), count,
                                                            [&](const Vector& x) { return action.apply(x); });
        for (int k = 0; k < count; ++k)
        {
            spectrum.emplace_back(part.energy_ev[k], part.residual_norm_ha[k]);
        }
    }
    std::ranges::sort(spectrum);
    EOMIPCCSDResult result;
    for (int k = 0; k < roots; ++k)
    {
        const auto [energy, residual] = spectrum[k];
        if (!std::isfinite(energy) || !(residual < 1e-9))
        {
            throw std::runtime_error("Unrestricted IP right residual did not converge");
        }
        result.energy_ev.push_back(energy);
        result.residual_norm_ha.push_back(residual);
    }
    result.converged = true;
    return result;
}
} // namespace ATV::cpu::scf::internal
