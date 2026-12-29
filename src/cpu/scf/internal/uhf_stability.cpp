#include "atomiverse/cpu/scf/internal/uhf_stability.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/stability.h"

namespace ATV::cpu::scf::internal
{
namespace
{
// Both the physical Fock and the real Hessian require J(Pa + Pb) - K(Ps).
std::array<RealMatrix, 2> spin_potentials(const ExactJK& jk, const std::array<RealMatrix, 2>& p)
{
    const RealMatrix total = p[0] + p[1];
    RealMatrix j;
    std::array<RealMatrix, 2> w;
    const JKRequest requests[] = {{&total, &j}, {p.data(), nullptr, w.data(), -1.}, {&p[1], nullptr, &w[1], -1.}};
    jk.compute(requests);
    for (auto& potential : w)
        potential += j;
    return w;
}
} // namespace

UHFStabilityResponse::UHFStabilityResponse(const SlaterDeterminant& det, const xt::xtensor<double, 2>& core,
                                           const ExactJK& jk)
    : jk_(jk)
{
    if (det.restricted() || det.generalized())
        throw std::invalid_argument("UHF stability requires an unrestricted determinant");
    using Spin = SlaterDeterminant::Spin;
    using xt::linalg::dot;
    for (int s = 0; s < 2; ++s)
    {
        const auto spin = s == 0 ? Spin::alpha : Spin::beta;
        const auto& c = det.coefficients(spin);
        const auto& f = det.occupations(spin);
        if (!std::ranges::all_of(c, [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument("UHF stability requires finite coefficients");
        std::vector<std::size_t> occ;
        std::vector<std::size_t> virt;
        for (std::size_t i = 0; i < f.size(); ++i)
        {
            if (f(i) != 0 && f(i) != 1)
                throw std::invalid_argument("UHF stability requires integer occupations");
            (f(i) == 1 ? occ : virt).push_back(i);
        }
        occupied_[s].coefficients = xt::view(c, xt::all(), xt::keep(occ));
        virtual_[s].coefficients = xt::view(c, xt::all(), xt::keep(virt));
    }
    // Reconstruct F from the determinant, independent of level shifts and DIIS.
    auto fock = spin_potentials(jk, {det.density(Spin::alpha), det.density(Spin::beta)});
    for (int s = 0; s < 2; ++s)
    {
        fock[s] += core;
        for (auto* space : {&occupied_[s], &virtual_[s]})
        {
            const auto& c = space->coefficients;
            if (c.size())
                space->fock = dot(xt::transpose(c), RealMatrix(dot(fock[s], c)));
        }
    }
}

// Seeger & Pople, JCP 66, 3045. Pack X_ai in row-major order (aa,bb or ab,ba).
// Each product uses cubic transforms and one AO contraction, with quadratic scratch.
RealVector UHFStabilityResponse::apply(Mode mode, const RealVector& trial) const
{
    using xt::linalg::dot;
    const bool mix = mode == Mode::spin_mixing;
    std::array<RealMatrix, 2> p;
    std::array<xt::xtensor<double, 2>, 2> x;
    std::size_t offset = 0;
    for (int s = 0; s < 2; ++s)
    {
        const auto& v = virtual_[s].coefficients;
        const auto& o = occupied_[mix ? 1 - s : s].coefficients;
        const auto count = v.shape()[1] * o.shape()[1];
        if (offset + count > trial.size())
            throw std::invalid_argument("UHF stability trial is too short");
        if (count == 0)
        {
            p[s] = xt::zeros<double>({v.shape()[0], o.shape()[0]});
            continue;
        }
        x[s] = xt::reshape_view(xt::view(trial, xt::range(offset, offset + count)), {v.shape()[1], o.shape()[1]});
        offset += count;
        const RealMatrix d = dot(RealMatrix(dot(v, x[s])), xt::transpose(o));
        if (mix)
        {
            p[s] = d;
        }
        else
        {
            p[s] = d + (mode == Mode::real ? 1. : -1.) * xt::transpose(d);
        }
    }
    if (offset != trial.size())
        throw std::invalid_argument("UHF stability trial is too long");

    std::array<RealMatrix, 2> w;
    if (mode == Mode::real)
    {
        w = spin_potentials(jk_, p);
    }
    else if (mix)
    {
        // P_ab = D_ab + D_ba^T. Pair symmetry gives K(P_ba) = K(P_ab)^T.
        p[0] += xt::transpose(p[1]);
        const JKRequest request{p.data(), nullptr, w.data(), -1.};
        jk_.compute({&request, 1});
        w[1] = xt::transpose(w[0]);
    }
    else
    {
        // Antisymmetric densities have identically zero Coulomb response.
        const JKRequest requests[] = {{p.data(), nullptr, w.data(), -1.}, {&p[1], nullptr, &w[1], -1.}};
        jk_.compute(requests);
    }
    RealVector result = xt::empty<double>({trial.size()});
    offset = 0;
    for (int s = 0; s < 2; ++s)
    {
        if (!x[s].size())
            continue;
        const auto& v = virtual_[s];
        const auto& o = occupied_[mix ? 1 - s : s];
        const xt::xtensor<double, 2> y = dot(v.fock, x[s]) - dot(x[s], o.fock) +
                                         dot(xt::transpose(v.coefficients), RealMatrix(dot(w[s], o.coefficients)));
        std::ranges::copy(y, result.begin() + offset);
        offset += y.size();
    }
    if (mode == Mode::real)
        result *= 2.;
    return result;
}

double UHFStabilityResponse::lowest(Mode mode) const
{
    const bool mix = mode == Mode::spin_mixing;
    const auto& a = occupied_[mix ? 1 : 0].fock;
    const auto& b = occupied_[mix ? 0 : 1].fock;
    const auto n = virtual_[0].fock.shape()[0] * a.shape()[0] + virtual_[1].fock.shape()[0] * b.shape()[0];
    if (!n)
        throw std::invalid_argument("UHF stability requires a nonempty occupied-virtual rotation space");
    RealVector gaps = xt::empty<double>({n});
    std::size_t index = 0;
    for (int s = 0; s < 2; ++s)
    {
        const auto& vv = virtual_[s].fock;
        const auto& oo = occupied_[mix ? 1 - s : s].fock;
        for (std::size_t v = 0; v < vv.shape()[0]; ++v)
        {
            for (std::size_t i = 0; i < oo.shape()[0]; ++i)
                gaps(index++) = (mode == Mode::real ? 2. : 1.) * (vv(v, v) - oo(i, i));
        }
    }
    return StabilityAnalysis::lowest_root(gaps, [&](const RealVector& x) { return apply(mode, x); }, 1e-7).value;
}
} // namespace ATV::cpu::scf::internal
