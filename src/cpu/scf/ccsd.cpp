/// @file cpu/scf/ccsd.cpp
/// @brief Closed-shell coupled-cluster amplitudes in spin-orbital form.
///
/// The amplitudes come from the spatial cycle of `CCSD` or `CC2`. EOM-CC2 needs
/// them, and the antisymmetrized integrals ⟨pq||rs⟩, over spin orbitals.

#include "atomiverse/cpu/scf/internal/ccsd_pack.h"

#include <cstddef>
#include <utility>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/scf/internal/spin_orbital_eri.h"

namespace ATV::cpu::scf
{

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
CCSDSolution spin_orbital_solution(const CcsdSpatialCycle& cycle, const xt::xtensor<double, 1>& eps,
                                   const CCSDResult& ground)
{
    const int n_occ_sp = cycle.no;
    const int n_vir_sp = cycle.nv;
    const int no = 2 * n_occ_sp;
    const int nv = 2 * n_vir_sp;
    CCSDSolution sol;
    sol.result = ground;
    sol.no = no;
    sol.nv = nv;
    sol.n_occ_sp = n_occ_sp;
    sol.n_vir_sp = n_vir_sp;
    if (n_vir_sp == 0)
        return sol;

    // Occupied α then β, virtual α then β.
    std::vector<SpinOrbital> so;
    for (const int spin : {0, 1})
    {
        for (int i = 0; i < n_occ_sp; ++i)
            so.push_back({i, spin});
    }
    for (const int spin : {0, 1})
    {
        for (int a = 0; a < n_vir_sp; ++a)
            so.push_back({n_occ_sp + a, spin});
    }

    auto g = [&](int p, int q, int r, int s) -> double {
        return antisym_eri(cycle.eri, so[static_cast<std::size_t>(p)], so[static_cast<std::size_t>(q)],
                           so[static_cast<std::size_t>(r)], so[static_cast<std::size_t>(s)]);
    };

    const auto No = static_cast<std::size_t>(no);
    const auto Nv = static_cast<std::size_t>(nv);
    xt::xtensor<double, 4> oooo = xt::zeros<double>({No, No, No, No});
    xt::xtensor<double, 4> ooov = xt::zeros<double>({No, No, No, Nv});
    xt::xtensor<double, 4> oovv = xt::zeros<double>({No, No, Nv, Nv});
    xt::xtensor<double, 4> ovov = xt::zeros<double>({No, Nv, No, Nv});
    xt::xtensor<double, 4> ovvv = xt::zeros<double>({No, Nv, Nv, Nv});
    xt::xtensor<double, 4> vvvv = xt::zeros<double>({Nv, Nv, Nv, Nv});

#pragma omp parallel for collapse(2) schedule(static) if (no * no > 4)
    for (int p = 0; p < no; ++p)
    {
        for (int q = 0; q < no; ++q)
        {
            for (int r = 0; r < no; ++r)
            {
                for (int s = 0; s < no; ++s)
                    oooo(p, q, r, s) = g(p, q, r, s);
                for (int s = 0; s < nv; ++s)
                    ooov(p, q, r, s) = g(p, q, r, no + s);
            }
            for (int r = 0; r < nv; ++r)
            {
                for (int s = 0; s < nv; ++s)
                    oovv(p, q, r, s) = g(p, q, no + r, no + s);
            }
        }
    }
#pragma omp parallel for collapse(2) schedule(static) if (no * nv > 4)
    for (int p = 0; p < no; ++p)
    {
        for (int q = 0; q < nv; ++q)
        {
            for (int r = 0; r < no; ++r)
            {
                for (int s = 0; s < nv; ++s)
                    ovov(p, q, r, s) = g(p, no + q, r, no + s);
            }
            for (int r = 0; r < nv; ++r)
            {
                for (int s = 0; s < nv; ++s)
                    ovvv(p, q, r, s) = g(p, no + q, no + r, no + s);
            }
        }
    }
#pragma omp parallel for collapse(2) schedule(static) if (nv > 2)
    for (int p = 0; p < nv; ++p)
    {
        for (int q = 0; q < nv; ++q)
        {
            for (int r = 0; r < nv; ++r)
            {
                for (int s = 0; s < nv; ++s)
                    vvvv(p, q, r, s) = g(no + p, no + q, no + r, no + s);
            }
        }
    }

    // f_ia = 0 on canonical orbitals.
    xt::xtensor<double, 2> foo = xt::zeros<double>({No, No});
    xt::xtensor<double, 2> fvv = xt::zeros<double>({Nv, Nv});
    std::vector<double> eps_so;
    eps_so.reserve(so.size());
    for (const SpinOrbital& orbital : so)
        eps_so.push_back(eps(static_cast<std::size_t>(orbital.spat)));
    for (int i = 0; i < no; ++i)
        foo(i, i) = eps_so[static_cast<std::size_t>(i)];
    for (int a = 0; a < nv; ++a)
        fvv(a, a) = eps_so[no + a];

    // The spatial T₂ is the α→a, β→b amplitude. The same-spin ones follow by
    // antisymmetry.
    xt::xtensor<double, 2> t1 = xt::zeros<double>({No, Nv});
    xt::xtensor<double, 4> t2 = xt::zeros<double>({No, No, Nv, Nv});
    const auto spin_o = [&](int i) { return i / n_occ_sp; };
    const auto spin_v = [&](int a) { return a / n_vir_sp; };
    for (int i = 0; i < no; ++i)
    {
        for (int a = 0; a < nv; ++a)
        {
            if (spin_o(i) == spin_v(a))
                t1(i, a) = cycle.t1(i % n_occ_sp, a % n_vir_sp);
            for (int j = 0; j < no; ++j)
            {
                for (int b = 0; b < nv; ++b)
                {
                    const int I = i % n_occ_sp;
                    const int J = j % n_occ_sp;
                    const int A = a % n_vir_sp;
                    const int B = b % n_vir_sp;
                    double value = 0.0;
                    if (spin_o(i) == spin_v(a) && spin_o(j) == spin_v(b))
                        value += cycle.t2(I, J, A, B);
                    if (spin_o(i) == spin_v(b) && spin_o(j) == spin_v(a))
                        value -= cycle.t2(I, J, B, A);
                    t2(i, j, a, b) = value;
                }
            }
        }
    }

    sol.t1 = std::move(t1);
    sol.t2 = std::move(t2);
    sol.oooo = std::move(oooo);
    sol.ooov = std::move(ooov);
    sol.oovv = std::move(oovv);
    sol.ovov = std::move(ovov);
    sol.ovvv = std::move(ovvv);
    sol.vvvv = std::move(vvvv);
    sol.foo = std::move(foo);
    sol.fvv = std::move(fvv);
    sol.fov = xt::zeros<double>({No, Nv});
    sol.eps_so = std::move(eps_so);
    return sol;
}

} // namespace ATV::cpu::scf
