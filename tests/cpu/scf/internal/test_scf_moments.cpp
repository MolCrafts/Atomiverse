// Frozen-density libcint/PySCF pins; no SCF solve or external engine in CTest.
#include "../pins/moments.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/scf_moments.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include <gtest/gtest.h>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

using namespace ATV;
using namespace ATV::cpu::scf;
namespace {
cpu::Frame frame_of(const moment_reference::Case& c) {
    const int natm = static_cast<int>(c.z.size());
    cpu::Frame f(natm);
    for (int a = 0; a < natm; ++a) {
        f.span(kAtom_atomic_number)[a] = c.z[a];
        f.span(kAtom_x)[a] = c.xyz[3 * a] * units::kBohrInAngstrom;
        f.span(kAtom_y)[a] = c.xyz[3 * a + 1] * units::kBohrInAngstrom;
        f.span(kAtom_z)[a] = c.xyz[3 * a + 2] * units::kBohrInAngstrom;
    }
    return f;
}
RealMatrix density(const moment_reference::Case& c) {
    RealMatrix p = xt::zeros<double>({c.nao, c.nao});
    const int n = c.nao * c.nao;
    for (int i = 0; i < c.nao; ++i)
        for (int j = 0; j < c.nao; ++j)
            p(i, j) = c.density[i * c.nao + j]
                      + (c.spin ? c.density[n + i * c.nao + j] : 0.0);
    return p;
}
} // namespace
TEST(ScfMoments, ContractedCartesianAndSphericalShellBlocksVsLibcint) {
    for (const auto& c : moment_reference::cases()) {
        SCOPED_TRACE(c.name);
        const auto f = frame_of(c);
        AtomList atoms(f, c.charge);
        atoms.apply_ecp("def2-ECP");
        const ShellList shells(atoms, BasisSet::Def2TZVPPD);
        const auto blocks = blocks_from_shells(shells.shells);
        xt::xtensor<double, 2> c2s;
        (void)internal::IntegralWorkspace::overlap(shells, &c2s);
        std::vector<int> sph_offset(blocks.size() + 1, 0);
        for (std::size_t i = 0; i < blocks.size(); ++i)
            sph_offset[i + 1] = sph_offset[i] + 2 * blocks[i].l + 1;
        for (const auto& b : c.blocks) {
            SCOPED_TRACE(&b - c.blocks.data());
            const auto& A = blocks.at(b.a);
            const auto& B = blocks.at(b.b);
            const int nc = b.na * b.nb;
            std::vector<double> buf(10 * nc, 123.0);
            internal::moment_block(A, B, buf.data());
            for (int i = 0; i < 10 * nc; ++i)
                EXPECT_NEAR(buf[i], b.cart[i], 1e-9) << i;
            xt::xtensor<double, 2> ca =
                xt::view(c2s, xt::range(A.ao_start, A.ao_start + A.n_cart),
                         xt::range(sph_offset[b.a], sph_offset[b.a + 1]));
            xt::xtensor<double, 2> cb =
                xt::view(c2s, xt::range(B.ao_start, B.ao_start + B.n_cart),
                         xt::range(sph_offset[b.b], sph_offset[b.b + 1]));
            const int ns = (2 * A.l + 1) * (2 * B.l + 1);
            for (int d = 0; d < 10; ++d) {
                xt::xtensor<double, 2> m = xt::zeros<double>({b.na, b.nb});
                std::copy_n(buf.data() + d * nc, nc, m.data());
                xt::xtensor<double, 2> sph =
                    xt::linalg::dot(xt::transpose(ca), xt::linalg::dot(m, cb));
                for (int i = 0; i < ns; ++i)
                    EXPECT_NEAR(sph.data()[i], b.sph[d * ns + i], 1e-9)
                        << d << ',' << i;
            }
        }
    }
}
TEST(ScfMoments, FrozenTotalDensityRawMomentsAndEffectiveCharges) {
    for (const auto& c : moment_reference::cases()) {
        SCOPED_TRACE(c.name);
        const auto f = frame_of(c);
        AtomList atoms(f, c.charge);
        atoms.apply_ecp("def2-ECP");
        for (std::size_t a = 0; a < c.z.size(); ++a)
            EXPECT_EQ(atoms.atoms[a].Z, c.z[a] == 53 ? 25 : c.z[a]);
        const ShellList shells(atoms, BasisSet::Def2TZVPPD);
        xt::xtensor<double, 2> c2s;
        const auto overlap = internal::IntegralWorkspace::overlap(shells, &c2s);
        const RealMatrix p = density(c);
        double count = 0;
        for (int i = 0; i < c.nao; ++i)
            for (int j = 0; j < c.nao; ++j)
                count += overlap(i, j) * p(j, i);
        EXPECT_NEAR(count, atoms.n_electrons, 1e-8);
        const internal::ScfMoments m(atoms.atoms, shells.shells, p, c2s);
        const RealMatrix cart = xt::linalg::dot(
            c2s, RealMatrix(xt::linalg::dot(p, xt::transpose(c2s))));
        const internal::ScfMoments mc(atoms.atoms, shells.shells, cart, {});
        for (int d = 0; d < 3; ++d) {
            EXPECT_NEAR(m.dipole[d], c.mu[d], 1e-9);
            EXPECT_NEAR(mc.dipole[d], c.mu[d], 1e-9);
        }
        for (int k = 0; k < 9; ++k) {
            EXPECT_NEAR(m.quadrupole_raw[k], c.q[k], 1e-8);
            EXPECT_NEAR(mc.quadrupole_raw[k], c.q[k], 1e-8);
            EXPECT_DOUBLE_EQ(m.quadrupole_raw[k],
                             m.quadrupole_raw[3 * (k % 3) + k / 3]);
        }
        EXPECT_GT(std::abs(m.quadrupole_raw[0] + m.quadrupole_raw[4]
                           + m.quadrupole_raw[8]),
                  1.0);
    }
}
TEST(ScfMoments, TranslationLawAndGhostNucleus) {
    const double t[3] = {.37, -.61, .23};
    for (int cidx : {0, 2}) {
        const auto& c = moment_reference::cases()[cidx];
        const auto f = frame_of(c);
        AtomList atoms(f, c.charge);
        const ShellList shells(atoms, BasisSet::Def2TZVPPD);
        xt::xtensor<double, 2> c2s;
        (void)internal::IntegralWorkspace::overlap(shells, &c2s);
        const RealMatrix p = density(c);
        const internal::ScfMoments m(atoms.atoms, shells.shells, p, c2s);
        auto moved = shells;
        for (auto& a : atoms.atoms)
            for (int d = 0; d < 3; ++d)
                a.pos[d] += t[d];
        for (auto& s : moved.shells)
            for (int d = 0; d < 3; ++d)
                s.center[d] += t[d];
        const internal::ScfMoments n(atoms.atoms, moved.shells, p, c2s);
        for (int d = 0; d < 3; ++d)
            EXPECT_NEAR(n.dipole[d], m.dipole[d] + c.charge * t[d], 1e-9);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                EXPECT_NEAR(n.quadrupole_raw[3 * a + b],
                            m.quadrupole_raw[3 * a + b] + t[a] * m.dipole[b]
                                + m.dipole[a] * t[b] + c.charge * t[a] * t[b],
                            1e-8);
    }
    const auto f = frame_of(moment_reference::cases()[0]);
    AtomList atoms(f, 0, {1});
    EXPECT_EQ(atoms.atoms[1].Z, 0);
    const ShellList shells(atoms, BasisSet::Def2TZVPPD);
    RealMatrix zero = xt::zeros<double>({shells.n_basis, shells.n_basis});
    const internal::ScfMoments n(atoms.atoms, shells.shells, zero, {});
    for (int d = 0; d < 3; ++d)
        EXPECT_NEAR(n.dipole[d],
                    8 * atoms.atoms[0].pos[d] + atoms.atoms[2].pos[d], 1e-14);
}
TEST(ScfMoments, IndependentFrameKeysInsertOverwriteAndUnits) {
    const auto& c = moment_reference::cases()[0];
    const auto base = frame_of(c);
    const AtomList atoms(base);
    const ShellList shells(atoms, BasisSet::Def2TZVPPD);
    xt::xtensor<double, 2> c2s;
    (void)internal::IntegralWorkspace::overlap(shells, &c2s);
    const internal::ScfMoments m(atoms.atoms, shells.shells, density(c), c2s);
    for (int present = 0; present < 4; ++present) {
        auto f = base;
        if (present & 1)
            f.meta.insert(kScfDipole, MetaF64x3{123, 123, 123});
        if (present & 2)
            f.meta.insert(kScfQuadrupoleRaw, MetaF64x9{123, 123, 123, 123, 123,
                                                       123, 123, 123, 123});
        f.meta.insert(kDipole, MetaF64x3{42, 43, 44});
        f.meta.insert(kQuadrupole, MetaF64x6{1, 2, 3, 4, 5, 6});
        m.publish(f);
        m.publish(f);
        for (int d = 0; d < 3; ++d)
            EXPECT_NEAR(f.meta.get(kScfDipole)[d],
                        c.mu[d] * units::kBohrInAngstrom, 1e-9);
        for (int k = 0; k < 9; ++k)
            EXPECT_NEAR(
                f.meta.get(kScfQuadrupoleRaw)[k],
                c.q[k] * units::kBohrInAngstrom * units::kBohrInAngstrom, 1e-8);
        EXPECT_EQ(f.meta.get(kDipole), (MetaF64x3{42, 43, 44}));
        EXPECT_EQ(f.meta.get(kQuadrupole), (MetaF64x6{1, 2, 3, 4, 5, 6}));
    }
}
TEST(ScfMoments, InvalidDimensionsAndOrbitalOrderReject) {
    auto f = frame_of(moment_reference::cases()[0]);
    const AtomList atoms(f);
    const ShellList shells(atoms, BasisSet::Def2TZVPPD);
    RealMatrix p = xt::zeros<double>({1, 1});
    EXPECT_THROW((internal::ScfMoments{atoms.atoms, shells.shells, p, {}}),
                 std::invalid_argument);
    auto b = blocks_from_shells(shells.shells).front();
    b.l = 4;
    double out[10];
    EXPECT_THROW(internal::moment_block(b, b, out), std::invalid_argument);
}
