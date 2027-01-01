/// @file tests/cpu/semiempirical/test_gfn2_spin_polarization.cpp
/// @brief GFN2 spin coupling and spin-polarized molecular forces.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

#include "cpu/semiempirical/gfn2_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
using atv_test::semiempirical::gfn2::Molecule;

namespace qm = atv_test::semiempirical;

namespace
{
TEST(GFN2, ConstructorRejectsInvalidSpinCoupling)
{
    EXPECT_THROW((GFN2{0, 1, DftbBoundary::cluster, std::numeric_limits<double>::infinity()}), std::invalid_argument);
    EXPECT_THROW((GFN2{0, 1, DftbBoundary::lattice, 1.}), std::invalid_argument);
}

TEST(GFN2, SetSpinPolarizationProtectsPreparedOrbitalChannels)
{
    auto h2 = qm::make_h2();
    cpu::FramePairs pairs(h2, 2., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    GFN2 method{0, 3};
    method.build({ctx, h2});
    EXPECT_THROW(method.set_spin_polarization(1.), std::logic_error);
    EXPECT_EQ(method.spin_scale(), 0.);
    method.destroy({ctx, h2});
    method.set_spin_polarization(1.);
    method.build({ctx, h2});
    method.set_spin_polarization(0.5);
    EXPECT_THROW(method.set_spin_polarization(0.), std::logic_error);
    EXPECT_EQ(method.spin_scale(), 0.5);
    method.destroy({ctx, h2});
}

TEST(GFN2, CalcForcesMatchesSpinPolarizedMolecules)
{
    // tblite 0.8.0, GFN2-xTB, neutral, uhf=M-1, spin-polarization 0 and 1,
    // 0 K, accuracy 1e-4, max-iter 500. Energy and relaxed shift in eV.
    // Z, xyz [Å], charges [e], negative gradient [eV/Å]. 27.211386245988 eV/Eh,
    // 1.8897261245650618 Bohr/Å. Omitting the interaction matches scale zero.
    const auto check = [](int multiplicity, double shared, double shift, const Molecule& molecule) {
        SCOPED_TRACE(molecule.name);
        cpu::Frame frame(static_cast<LocalInt>(molecule.atoms.size()));
        frame.box = cpu::Box::cubic(20.);
        for (std::size_t i = 0; i < molecule.atoms.size(); ++i)
        {
            const auto& atom = molecule.atoms[i];
            frame.span(kAtom_atomic_number)[i] = static_cast<int>(atom[0]);
            frame.span(kAtom_x)[i] = static_cast<StorageReal>(atom[1]);
            frame.span(kAtom_y)[i] = static_cast<StorageReal>(atom[2]);
            frame.span(kAtom_z)[i] = static_cast<StorageReal>(atom[3]);
        }
        GFN2 common{0, multiplicity};
        GFN2 method{0, multiplicity};
        method.set_spin_polarization(1.);
        cpu::Frame shared_frame = frame;
        const auto evaluate = [](GFN2& model, cpu::Frame& geometry) {
            model.set_max_iter(500);
            model.set_convergence(2e-9);
            model.calc_forces(geometry);
            EXPECT_LT(model.last_scc_residual(), model.tol());
        };
        evaluate(common, shared_frame);
        evaluate(method, frame);
        if (molecule.name == "CH3")
        {
            // First C-H entry of the total bond-orders matrix, tblite 0.8.0
            // with the same settings and coordinates as the energy below.
            EXPECT_NEAR(common.last_bond_orders().at(1), 0.9950602218506386, 1e-5);
            EXPECT_NEAR(method.last_bond_orders().at(1), 0.9886862726671877, 1e-5);
        }
        EXPECT_NEAR(common.last_energy(), shared, 1e-4);
        EXPECT_NEAR(method.last_energy(), molecule.energy, 1e-4);
        EXPECT_NEAR(method.last_energy() - common.last_energy(), shift, 1e-4);
        ASSERT_EQ(method.last_charges().size(), molecule.atoms.size());
        for (std::size_t i = 0; i < molecule.atoms.size(); ++i)
        {
            const auto& atom = molecule.atoms[i];
            EXPECT_NEAR(method.last_charges()[i], atom[4], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fx)[i], atom[5], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fy)[i], atom[6], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fz)[i], atom[7], 1e-3);
        }
        // Check stability against a tighter final exact SCC solve (1e-10 Eh).
        const double energy = method.last_energy();
        method.set_convergence(2e-10);
        method.calc_forces(frame);
        EXPECT_NEAR(energy, method.last_energy(), 1e-10 * 27.211386245988);

        // At zero scale the same orbitals must give identical results, even after a split solve.
        method.set_spin_polarization(0.);
        EXPECT_TRUE(std::isnan(method.last_energy()));
        EXPECT_TRUE(method.last_charges().empty());
        EXPECT_TRUE(method.last_bond_orders().empty());
        EXPECT_EQ(method.last_scc_iterations(), 0);
        EXPECT_EQ(method.last_scc_residual(), 0.);
        evaluate(method, frame);
        EXPECT_DOUBLE_EQ(method.last_energy(), common.last_energy());
        EXPECT_TRUE(std::ranges::equal(method.last_charges(), common.last_charges()));
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            for (std::size_t i = 0; i < molecule.atoms.size(); ++i)
                EXPECT_DOUBLE_EQ(frame.span(key)[i], shared_frame.span(key)[i]);
        }
    };
    check(2, -96.92236607057697, -0.385492362061413,
          {"CH3",
           -97.30785843263833,
           {
               {6, 0, 0, 0, -0.14606381045315553, 0.0658392581888323, 0.17536060273851317, 0.03319807182520776},
               {1, 1.09, 0.03, 0.02, 0.04759173020560237, -0.7181583284607443, -0.021258898226496924,
                -0.020319088033318885},
               {1, -0.56, 0.94, -0.04, 0.04866215895512083, 0.39107507678837633, -0.7970383668571929,
                0.02728891475756709},
               {1, -0.51, -0.96, 0.05, 0.04980992129243256, 0.26124399348353505, 0.6429366623451755,
                -0.04016789854945592},
           }});
    check(
        3, -79.81693124178963, -1.3516582974999096,
        {"CH2",
         -81.16858953928956,
         {
             {6, 0, 0, 0, -0.1287187221725976, -0.18200091268551297, 2.318797311829091, 0.23581034131603454},
             {1, 1.08, 0.08, -0.02, 0.0682012917645538, -0.4779755147441804, -0.5138611145281763, -0.03883251328448836},
             {1, -0.63, 0.94, 0.11, 0.060517430408047135, 0.6599764274296922, -1.804936197300915, -0.1969778280315462},
         }});
    check(
        3, -214.63331455515802, -0.757878447503515,
        {"O2",
         -215.3911930026614,
         {
             {8, 0, 0, 0, 4.884981308350689e-15, 6.428917998284721, 0.932438488300837, 0.6870599387479878},
             {8, 1.31, 0.19, 0.14, -6.217248937900877e-15, -6.428917998284721, -0.932438488300837, -0.6870599387479878},
         }});
    check(2, -94.5446230093965, -0.22865320745397355,
          {"PH2",
           -94.77327621685066,
           {
               {15, 0, 0, 0, -0.12335292947524451, 0.08266380671882839, 0.6713205010409726, 0.02541649260047306},
               {1, 1.4, 0.05, -0.03, 0.0670464416266634, -0.12353400587615367, -0.0009715919372505952,
                0.002787103174295188},
               {1, -0.08, 1.43, 0.06, 0.05630648784857817, 0.0408701991573249, -0.6703489091037222,
                -0.028203595774768258},
           }});
    check(2, -10.707211470600663, -0.974507769934446,
          {"H",
           -11.68171924053511,
           {
               {1, 0, 0, 0, -2.220446049250313e-16, 0, 0, 0},
           }});
}
} // namespace
