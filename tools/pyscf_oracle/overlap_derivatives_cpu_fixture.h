// Immutable input copied from dft/gaussian-overlap-derivatives-cuda at d101e8c75.
// First five records of the original binary (SHA256
// c6ef1614d00768faf9057433ecf253a396cce12e59f6da3923419ddc3c5b38c7); the 29 MB
// whole-SPICE record is not checked in.
// Offline fixture reader and retained scalar TEST/BENCHMARK reference only.
// The production engine does not include this file. Derivative identity copied from landed
// tests/cpu/scf/test_def2_tzvppd.cpp:expect_bra_derivative, both explicit legs;
// libcint 6.2.0 g1e.c/grad1.c, Apache-2.0, Copyright 2013 Qiming Sun.
#pragma once
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <xtensor-blas/xlinalg.hpp>
namespace overlap_derivatives_cpu_fixture {
using namespace ATV;
using namespace ATV::cpu::scf;
struct Fixture {
    std::string name;
    int natm, ncart, nsph, nbas, charge, spin;
    std::vector<int> z;
    std::vector<double> xyz, w, wcart, cart, sph, pulay_cart, pulay_sph;
};
template <class T>
void read(std::istream& in, T* p, std::size_t n) {
    if (n && !in.read(reinterpret_cast<char*>(p), n * sizeof(T)))
        throw std::runtime_error("truncated overlap fixture");
}
template <class T>
std::vector<T> vector(std::istream& in, std::size_t n) {
    if (n > (1ull << 28))
        throw std::runtime_error("oversized overlap fixture");
    std::vector<T> v(n);
    read(in, v.data(), n);
    return v;
}
inline std::vector<Fixture> load() {
    std::ifstream in(std::filesystem::path(__FILE__).parent_path()
                         / "pins/overlap_derivatives_cpu.bin",
                     std::ios::binary);
    char magic[8];
    read(in, magic, 8);
    if (std::string(magic, 8) != "ATVOD001")
        throw std::runtime_error("overlap fixture magic");
    std::uint32_t count;
    read(in, &count, 1);
    if (count != 5)
        throw std::runtime_error("overlap fixture case count");
    std::vector<Fixture> all;
    for (std::uint32_t k = 0; k < count; ++k) {
        Fixture f;
        std::uint32_t n;
        read(in, &n, 1);
        if (n > 100)
            throw std::runtime_error("overlap fixture name");
        auto name = vector<char>(in, n);
        f.name.assign(name.begin(), name.end());
        int dims[6];
        read(in, dims, 6);
        f.natm = dims[0];
        f.ncart = dims[1];
        f.nsph = dims[2];
        f.nbas = dims[3];
        f.charge = dims[4];
        f.spin = dims[5];
        if (f.natm < 1 || f.natm > 60 || f.ncart < 1 || f.ncart > 2000
            || f.nsph < 1 || f.nsph > f.ncart || f.nbas < 1 || f.nbas > 1000)
            throw std::runtime_error("overlap fixture dimensions");
        f.z = vector<int>(in, f.natm);
        f.xyz = vector<double>(in, 3 * f.natm);
        f.w = vector<double>(in, f.nsph * f.nsph);
        f.wcart = vector<double>(in, f.ncart * f.ncart);
        std::uint64_t sizes[2];
        read(in, sizes, 2);
        f.cart = vector<double>(in, sizes[0]);
        f.sph = vector<double>(in, sizes[1]);
        f.pulay_cart = vector<double>(in, 3 * f.nbas);
        f.pulay_sph = vector<double>(in, 3 * f.nbas);
        all.push_back(std::move(f));
    }
    if (in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("overlap fixture trailing bytes");
    return all;
}
inline cpu::Frame frame(const Fixture& c) {
    cpu::Frame f(c.natm);
    for (int a = 0; a < c.natm; ++a) {
        f.span(kAtom_atomic_number)[a] = c.z[a];
        f.span(kAtom_x)[a] = c.xyz[3 * a] * units::kBohrInAngstrom;
        f.span(kAtom_y)[a] = c.xyz[3 * a + 1] * units::kBohrInAngstrom;
        f.span(kAtom_z)[a] = c.xyz[3 * a + 2] * units::kBohrInAngstrom;
    }
    return f;
}
struct Basis {
    AtomList atoms;
    ShellList shells;
    xt::xtensor<double, 2> c2s;
    explicit Basis(const Fixture& f) : atoms(frame(f), f.charge) {
        atoms.apply_ecp("def2-ECP");
        shells = ShellList(atoms, BasisSet::Def2TZVPPD);
        (void)internal::IntegralWorkspace::overlap(shells, &c2s);
        if (int(shells.shells.size()) != f.ncart
            || int(c2s.shape()[1]) != f.nsph
            || int(blocks_from_shells(shells.shells).size()) != f.nbas)
            throw std::runtime_error("overlap basis dimensions");
    }
    std::vector<double> transform() const { return {c2s.begin(), c2s.end()}; }
    void geometry(const std::vector<double>& xyz) {
        if (xyz.size() != 3 * atoms.atoms.size())
            throw std::runtime_error("reference geometry size");
        for (std::size_t a = 0; a < atoms.atoms.size(); ++a)
            for (int d = 0; d < 3; ++d)
                atoms.atoms[a].pos[d] = xyz[3 * a + d];
        for (std::size_t i = 0; i < shells.shells.size(); ++i)
            for (int d = 0; d < 3; ++d)
                shells.shells[i].center[d] = xyz[3 * shells.atom_of[i] + d];
    }
};
struct Result {
    std::vector<double> cart, sph, pulay;
};
inline Result cpu_reference(const Basis& basis, const std::vector<double>& w,
                            bool spherical = true) {
    auto blocks = blocks_from_shells(basis.shells.shells);
    int nb = blocks.size(), nc = basis.shells.shells.size(),
        ns = basis.c2s.shape()[1], n = spherical ? ns : nc;
    if (w.size() != std::size_t(n) * n)
        throw std::runtime_error("reference W dimensions");
    RealMatrix wm = RealMatrix::from_shape({std::size_t(n), std::size_t(n)});
    std::copy(w.begin(), w.end(), wm.begin());
    RealMatrix wc;
    if (spherical)
        wc = xt::linalg::dot(basis.c2s,
                             xt::linalg::dot(wm, xt::transpose(basis.c2s)));
    else
        wc = wm;
    int np = nb * (nb + 1) / 2;
    std::vector<std::pair<int, int>> pairs;
    std::vector<std::size_t> co{0}, so{0};
    std::vector<int> sloc{0};
    for (auto& a : blocks)
        sloc.push_back(sloc.back() + 2 * a.l + 1);
    for (int a = 0; a < nb; ++a)
        for (int b = 0; b <= a; ++b) {
            pairs.push_back({a, b});
            co.push_back(co.back() + 6 * blocks[a].n_cart * blocks[b].n_cart);
            so.push_back(so.back()
                         + 6 * (2 * blocks[a].l + 1) * (2 * blocks[b].l + 1));
        }
    Result r;
    r.cart.resize(co.back());
    if (spherical)
        r.sph.resize(so.back());
    r.pulay.resize(3 * nb);
    std::vector<std::array<double, 6>> partial(np);
// Same scalar primitive identity and stored transform as the four landed
// OverlapDerivative units. Scheduling alone is parallel; no CPU production
// kernel is replaced, and no excluded ownership/gradient code is called.
#pragma omp parallel for schedule(dynamic, 4)
    for (int p = 0; p < np; ++p) {
        auto [a, b] = pairs[p];
        auto& A = blocks[a];
        auto& B = blocks[b];
        int count = A.n_cart * B.n_cart;
        int aang[kMaxNCart][3], bang[kMaxNCart][3];
        fill_cart_comps(A.l, aang);
        fill_cart_comps(B.l, bang);
        double* out = r.cart.data() + co[p];
        for (int i = 0; i < A.n_cart; ++i)
            for (int j = 0; j < B.n_cart; ++j)
                for (int ap = 0; ap < A.n_prim; ++ap)
                    for (int bp = 0; bp < B.n_prim; ++bp)
                        for (int d = 0; d < 3; ++d) {
                            double coeff = A.coeff[ap] * B.coeff[bp];
                            int raised[3] = {aang[i][0], aang[i][1],
                                             aang[i][2]};
                            ++raised[d];
                            double v = 2 * A.alpha[ap]
                                       * native::overlap_prim_3d(
                                           raised, bang[j], A.alpha[ap],
                                           A.center, B.alpha[bp], B.center);
                            if (aang[i][d]) {
                                raised[d] -= 2;
                                v -= aang[i][d]
                                     * native::overlap_prim_3d(
                                         raised, bang[j], A.alpha[ap], A.center,
                                         B.alpha[bp], B.center);
                            }
                            out[d * count + i * B.n_cart + j] += coeff * v;
                            raised[0] = bang[j][0];
                            raised[1] = bang[j][1];
                            raised[2] = bang[j][2];
                            ++raised[d];
                            v = 2 * B.alpha[bp]
                                * native::overlap_prim_3d(
                                    aang[i], raised, A.alpha[ap], A.center,
                                    B.alpha[bp], B.center);
                            if (bang[j][d]) {
                                raised[d] -= 2;
                                v -= bang[j][d]
                                     * native::overlap_prim_3d(
                                         aang[i], raised, A.alpha[ap], A.center,
                                         B.alpha[bp], B.center);
                            }
                            out[(3 + d) * count + i * B.n_cart + j] +=
                                coeff * v;
                        }
        for (int i = 0; i < A.n_cart; ++i)
            for (int j = 0; j < B.n_cart; ++j) {
                double weight =
                    wc(A.ao_start + i, B.ao_start + j)
                    + (a == b ? 0. : wc(B.ao_start + j, A.ao_start + i));
                for (int k = 0; k < 6; ++k)
                    partial[p][k] -= weight * out[k * count + i * B.n_cart + j];
            }
        if (spherical) {
            int sa = 2 * A.l + 1, sb = 2 * B.l + 1;
            for (int k = 0; k < 6; ++k)
                for (int i = 0; i < sa; ++i)
                    for (int j = 0; j < sb; ++j) {
                        double v = 0.;
                        for (int u = 0; u < A.n_cart; ++u)
                            if (basis.c2s(A.ao_start + u, sloc[a] + i) != 0.)
                                for (int t = 0; t < B.n_cart; ++t)
                                    if (basis.c2s(B.ao_start + t, sloc[b] + j)
                                        != 0.)
                                        v += basis.c2s(A.ao_start + u,
                                                       sloc[a] + i)
                                             * out[k * count + u * B.n_cart + t]
                                             * basis.c2s(B.ao_start + t,
                                                         sloc[b] + j);
                        r.sph[so[p] + k * sa * sb + i * sb + j] = v;
                    }
        }
    }
    for (int p = 0; p < np; ++p)
        for (int d = 0; d < 3; ++d) {
            r.pulay[3 * pairs[p].first + d] += partial[p][d];
            r.pulay[3 * pairs[p].second + d] += partial[p][3 + d];
        }
    return r;
}
inline double error(const std::vector<double>& a,
                    const std::vector<double>& b) {
    if (a.size() != b.size())
        throw std::runtime_error("overlap output dimension");
    double err = 0.;
    for (std::size_t i = 0; i < a.size(); ++i) {
        double e = std::abs(a[i] - b[i]);
        if (!std::isfinite(e))
            throw std::runtime_error("nonfinite overlap output");
        err = std::max(err, e);
    }
    return err;
}
inline double translation(const std::vector<double>& cart,
                          const std::vector<native::ShellBlock>& blocks) {
    double err = 0.;
    std::size_t offset = 0;
    for (int a = 0; a < int(blocks.size()); ++a)
        for (int b = 0; b <= a; ++b) {
            int n = blocks[a].n_cart * blocks[b].n_cart;
            for (int k = 0; k < 3 * n; ++k)
                err = std::max(
                    err, std::abs(cart[offset + k] + cart[offset + 3 * n + k]));
            offset += 6 * n;
        }
    return err;
}
} // namespace overlap_derivatives_cpu_fixture
