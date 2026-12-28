// Overlap derivatives and Pulay terms at a given energy-weighted density,
// def2-TZVPPD, PySCF 2.15.1 / libcint 6.2.0. Bohr; Hartree/Bohr.
#pragma once
#include "../../../support/reference.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
#include <xtensor-blas/xlinalg.hpp>
namespace overlap_derivatives_cpu_fixture
{
using namespace ATV;
using namespace ATV::cpu::scf;
struct Fixture
{
    std::string name;
    int natm{}, ncart{}, nsph{}, nbas{}, charge{}, spin{};
    std::vector<int> z;
    std::vector<double> xyz, w, wcart, cart, sph, pulay_cart, pulay_sph;
    void read(atv_test::Reference& in)
    {
        in(name, natm, ncart, nsph, nbas, charge, spin, z, xyz, w, wcart, cart, sph, pulay_cart, pulay_sph);
    }
};
inline std::vector<Fixture> load() { return atv_test::Reference::load<std::vector<Fixture>>("overlap_derivatives"); }
inline cpu::Frame frame(const Fixture& c)
{
    cpu::Frame f(c.natm);
    for (int a = 0; a < c.natm; ++a)
    {
        f.span(kAtom_atomic_number)[a] = c.z[a];
        f.span(kAtom_x)[a] = c.xyz[std::size_t{3} * a] * units::kBohrInAngstrom;
        f.span(kAtom_y)[a] = c.xyz[3 * a + 1] * units::kBohrInAngstrom;
        f.span(kAtom_z)[a] = c.xyz[3 * a + 2] * units::kBohrInAngstrom;
    }
    return f;
}
struct Basis
{
    AtomList atoms;
    ShellList shells;
    xt::xtensor<double, 2> c2s;
    explicit Basis(const Fixture& f) : atoms(frame(f), f.charge)
    {
        atoms.apply_ecp("def2-ECP");
        shells = ShellList(atoms, BasisSet::Def2TZVPPD);
        (void)internal::IntegralWorkspace::overlap(shells, &c2s);
        if (static_cast<int>(shells.shells.size()) != f.ncart || static_cast<int>(c2s.shape()[1]) != f.nsph ||
            static_cast<int>(blocks_from_shells(shells.shells).size()) != f.nbas)
            throw std::runtime_error("overlap basis dimensions");
    }
    [[nodiscard]] std::vector<double> transform() const { return {c2s.begin(), c2s.end()}; }
    void geometry(const std::vector<double>& xyz)
    {
        if (xyz.size() != 3 * atoms.atoms.size())
            throw std::runtime_error("reference geometry size");
        for (std::size_t a = 0; a < atoms.atoms.size(); ++a)
        {
            for (int d = 0; d < 3; ++d)
                atoms.atoms[a].pos[d] = xyz[3 * a + d];
        }
        for (std::size_t i = 0; i < shells.shells.size(); ++i)
        {
            for (int d = 0; d < 3; ++d)
                shells.shells[i].center[d] = xyz[3 * shells.atom_of[i] + d];
        }
    }
};
struct Result
{
    std::vector<double> cart, sph, pulay;
};
// NOLINTNEXTLINE(readability-function-cognitive-complexity): nested loops over a shell pair and its primitives
inline Result cpu_reference(const Basis& basis, const std::vector<double>& w, bool spherical = true)
{
    auto blocks = blocks_from_shells(basis.shells.shells);
    int nb = static_cast<int>(blocks.size());
    int nc = static_cast<int>(basis.shells.shells.size());
    int ns = static_cast<int>(basis.c2s.shape()[1]);
    int n = spherical ? ns : nc;
    if (w.size() != static_cast<std::size_t>(n) * n)
        throw std::runtime_error("reference W dimensions");
    RealMatrix wm = RealMatrix::from_shape({static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
    std::ranges::copy(w, wm.begin());
    RealMatrix wc;
    if (spherical)
    {
        wc = xt::linalg::dot(basis.c2s, xt::linalg::dot(wm, xt::transpose(basis.c2s)));
    }
    else
    {
        wc = wm;
    }
    int np = nb * (nb + 1) / 2;
    std::vector<std::pair<int, int>> pairs;
    std::vector<std::size_t> co{0};
    std::vector<std::size_t> so{0};
    std::vector<int> sloc{0};
    for (auto& a : blocks)
        sloc.push_back(sloc.back() + 2 * a.l + 1);
    for (int a = 0; a < nb; ++a)
    {
        for (int b = 0; b <= a; ++b)
        {
            pairs.emplace_back(a, b);
            co.push_back(co.back() + std::size_t{6} * blocks[a].n_cart * blocks[b].n_cart);
            so.push_back(so.back() + std::size_t{6} * (2 * blocks[a].l + 1) * (2 * blocks[b].l + 1));
        }
    }
    Result r;
    r.cart.resize(co.back());
    if (spherical)
        r.sph.resize(so.back());
    r.pulay.resize(std::size_t{3} * nb);
    std::vector<std::array<double, 6>> partial(np);
// Same scalar primitive identity and stored transform as the four landed
// OverlapDerivative units. Scheduling alone is parallel; no CPU production
// kernel is replaced, and no excluded ownership/gradient code is called.
#pragma omp parallel for schedule(dynamic, 4)
    for (int p = 0; p < np; ++p)
    {
        auto [a, b] = pairs[p];
        auto& A = blocks[a];
        auto& B = blocks[b];
        int count = A.n_cart * B.n_cart;
        int aang[kMaxNCart][3];
        int bang[kMaxNCart][3];
        fill_cart_comps(A.l, aang);
        fill_cart_comps(B.l, bang);
        double* out = r.cart.data() + co[p];
        for (int i = 0; i < A.n_cart; ++i)
        {
            for (int j = 0; j < B.n_cart; ++j)
            {
                for (int ap = 0; ap < A.n_prim; ++ap)
                {
                    for (int bp = 0; bp < B.n_prim; ++bp)
                    {
                        for (int d = 0; d < 3; ++d)
                        {
                            double coeff = A.coeff[ap] * B.coeff[bp];
                            int raised[3] = {aang[i][0], aang[i][1], aang[i][2]};
                            ++raised[d];
                            double v =
                                2 * A.alpha[ap] *
                                native::overlap_prim_3d(raised, bang[j], A.alpha[ap], A.center, B.alpha[bp], B.center);
                            if (aang[i][d])
                            {
                                raised[d] -= 2;
                                v -= aang[i][d] * native::overlap_prim_3d(raised, bang[j], A.alpha[ap], A.center,
                                                                          B.alpha[bp], B.center);
                            }
                            out[d * count + i * B.n_cart + j] += coeff * v;
                            raised[0] = bang[j][0];
                            raised[1] = bang[j][1];
                            raised[2] = bang[j][2];
                            ++raised[d];
                            v = 2 * B.alpha[bp] *
                                native::overlap_prim_3d(aang[i], raised, A.alpha[ap], A.center, B.alpha[bp], B.center);
                            if (bang[j][d])
                            {
                                raised[d] -= 2;
                                v -= bang[j][d] * native::overlap_prim_3d(aang[i], raised, A.alpha[ap], A.center,
                                                                          B.alpha[bp], B.center);
                            }
                            out[(3 + d) * count + i * B.n_cart + j] += coeff * v;
                        }
                    }
                }
            }
        }
        for (int i = 0; i < A.n_cart; ++i)
        {
            for (int j = 0; j < B.n_cart; ++j)
            {
                double weight = wc(A.ao_start + i, B.ao_start + j) + (a == b ? 0. : wc(B.ao_start + j, A.ao_start + i));
                for (int k = 0; k < 6; ++k)
                    partial[p][k] -= weight * out[k * count + i * B.n_cart + j];
            }
        }
        if (spherical)
        {
            int sa = 2 * A.l + 1;
            int sb = 2 * B.l + 1;
            for (int k = 0; k < 6; ++k)
            {
                for (int i = 0; i < sa; ++i)
                {
                    for (int j = 0; j < sb; ++j)
                    {
                        double v = 0.;
                        for (int u = 0; u < A.n_cart; ++u)
                        {
                            if (basis.c2s(A.ao_start + u, sloc[a] + i) != 0.)
                            {
                                for (int t = 0; t < B.n_cart; ++t)
                                {
                                    if (basis.c2s(B.ao_start + t, sloc[b] + j) != 0.)
                                    {
                                        v += basis.c2s(A.ao_start + u, sloc[a] + i) *
                                             out[k * count + u * B.n_cart + t] * basis.c2s(B.ao_start + t, sloc[b] + j);
                                    }
                                }
                            }
                        }
                        r.sph[so[p] + static_cast<std::size_t>(k) * sa * sb + static_cast<std::size_t>(i) * sb + j] = v;
                    }
                }
            }
        }
    }
    for (int p = 0; p < np; ++p)
    {
        for (int d = 0; d < 3; ++d)
        {
            r.pulay[3 * pairs[p].first + d] += partial[p][d];
            r.pulay[3 * pairs[p].second + d] += partial[p][3 + d];
        }
    }
    return r;
}
inline double error(const std::vector<double>& a, const std::vector<double>& b)
{
    if (a.size() != b.size())
        throw std::runtime_error("overlap output dimension");
    double err = 0.;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        double e = std::abs(a[i] - b[i]);
        if (!std::isfinite(e))
            throw std::runtime_error("nonfinite overlap output");
        err = std::max(err, e);
    }
    return err;
}
inline double translation(const std::vector<double>& cart, const std::vector<native::ShellBlock>& blocks)
{
    double err = 0.;
    std::size_t offset = 0;
    for (int a = 0; a < static_cast<int>(blocks.size()); ++a)
    {
        for (int b = 0; b <= a; ++b)
        {
            int n = blocks[a].n_cart * blocks[b].n_cart;
            for (int k = 0; k < 3 * n; ++k)
                err = std::max(err, std::abs(cart[offset + k] + cart[offset + std::size_t{3} * n + k]));
            offset += std::size_t{6} * n;
        }
    }
    return err;
}
} // namespace overlap_derivatives_cpu_fixture
