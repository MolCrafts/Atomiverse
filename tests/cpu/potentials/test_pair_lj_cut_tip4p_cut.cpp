/// @file tests/cpu/potentials/test_pair_lj_cut_tip4p_cut.cpp
/// @brief Unit tests of `cpu::PairLJCutTip4pCut`
///        (cpu/potentials/pair_lj_cut_tip4p_cut.h): M-site geometry, dimer
///        energy/force vs an offline LAMMPS pin, the virial of the
///        redistributed M-site force (`pair_virial_helpers.h`) and the ghost
///        contract.
///
/// Pin: LAMMPS (units lj on the metal data file, pair_style lj/cut/tip4p/cut,
/// pair_modify shift yes). Classical MD multiplies the lj row
/// (qqrd2e = 1), so the pin is the lj twin of the units metal run.
/// No live LAMMPS in ctest.

#include <algorithm>
#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/io/lammps_real.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_tip4p_cut.h"

#include "cpu/potentials/ghost_charge_helpers.h"
#include "cpu/potentials/pair_virial_helpers.h"

using namespace ATV;

namespace pot_test = atv_test::potentials;

namespace
{

// Classic Jorgensen TIP4P geometry / charges.
constexpr double kROH = 0.9572;
constexpr double kThetaDeg = 104.52;
constexpr double kQDist = 0.15;
constexpr double kEpsKcal = 0.1550;
constexpr double kSigma = 3.15365;
constexpr double kCut = 10.0;
constexpr double kQO = -1.04;
constexpr double kQH = 0.52;

// Offline pin — LAMMPS 30 Mar 2026 develop, units lj, shift yes,
// thermo_modify norm no.
constexpr double kPinE = 0.089967579970548813839;
constexpr double kPinFx[6] = {-0.34395137810991172067, -0.073568282871541268442, -0.0040156029677293472377,
                              0.34395137810991160965,  0.073568282871541296197,  0.0040156029677293515745};
constexpr double kPinFz[6] = {0.023047558770996984245, -0.02189096183059165493,  -0.0011565969404053501324,
                              0.023047558770996998123, -0.021890961830591634113, -0.0011565969404053520839};

double theta_rad() { return kThetaDeg * units::kDegreeInRad; }

double eps_ev() { return cpu::kcal_per_mol_to_ev(kEpsKcal); }

cpu::PairLJCutTip4pCut make_tip4p()
{
    auto scaled =
        cpu::PairLJCutTip4pCut(/*type_O=*/0, /*type_H=*/1, kQDist, kROH, theta_rad(), eps_ev(), kSigma, kCut, kCut);
    scaled.set_special_bonds(0.0, 0.0, 0.0);
    return scaled;
}

/// Two waters matching oracle data.tip4p_dimer_metal (types 0=O, 1=H).
cpu::Frame tip4p_dimer()
{
    const double half = 0.5 * theta_rad();
    const double s = std::sin(half);
    const double c = std::cos(half);
    // water1 at origin; water2 O at 2.8 Å, rotated π about z
    const double ox2 = 2.8;
    cpu::Frame f(6);
    // O1
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    // H1, H2
    f.span(kAtom_x)[1] = kROH * s;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = kROH * c;
    f.span(kAtom_x)[2] = -kROH * s;
    f.span(kAtom_y)[2] = 0;
    f.span(kAtom_z)[2] = kROH * c;
    // O2
    f.span(kAtom_x)[3] = ox2;
    f.span(kAtom_y)[3] = 0;
    f.span(kAtom_z)[3] = 0;
    // H of water2 (phi = π)
    f.span(kAtom_x)[4] = ox2 - kROH * s;
    f.span(kAtom_y)[4] = 0;
    f.span(kAtom_z)[4] = kROH * c;
    f.span(kAtom_x)[5] = ox2 + kROH * s;
    f.span(kAtom_y)[5] = 0;
    f.span(kAtom_z)[5] = kROH * c;

    const int types[6] = {0, 1, 1, 0, 1, 1};
    const double mass[6] = {15.9994, 1.008, 1.008, 15.9994, 1.008, 1.008};
    const double q[6] = {kQO, kQH, kQH, kQO, kQH, kQH};
    for (int i = 0; i < 6; ++i)
    {
        f.span(kAtom_type)[i] = types[i];
        f.span(kAtom_mass)[i] = mass[i];
        f.span(kAtom_charge)[i] = q[i];
        f.span(kAtom_tag)[i] = i + 1; // consecutive O,H1,H2
    }
    f.box = cpu::Box::cubic(20.0);
    f.clear_tag_index();
    f.rebuild_tag_index(0, f.nlocal());
    f.add_bond(1, 2, 0);
    f.add_bond(1, 3, 0);
    f.add_bond(4, 5, 0);
    f.add_bond(4, 6, 0);
    f.add_angle(2, 1, 3, 0);
    f.add_angle(5, 4, 6, 0);
    f.build_special_list();
    return f;
}

void run_eval(cpu::Frame& f, cpu::PairLJCutTip4pCut pair)
{
    cpu::Evaluate eval;
    eval.set_neighbor(cpu::md::NeighborList<>{pair.neighbor_cutoff(), 0.3, 1, 0, true});
    eval.set_evaluator(std::move(pair));
    eval.enable_profiling(ATV::ProfileLevel::off);
    eval.build();
    eval.run(f);
}

} // namespace

TEST(PairLJCutTip4pCut, RequiresTagIndexForHydrogenPartners) { EXPECT_TRUE(make_tip4p().requires_tag_index()); }

TEST(PairLJCutTip4pCut, AlphaIsQdistOverProjectedBond)
{
    auto p = make_tip4p();
    // α = qdist / (cos(θ/2) r_OH)
    const double half = 0.5 * theta_rad();
    const double alpha_ref = kQDist / (std::cos(half) * kROH);
    EXPECT_NEAR(p.alpha(), alpha_ref, 1e-15);
}

TEST(PairLJCutTip4pCut, ComputeNewsitePlacesMSiteAtQdist)
{
    auto p = make_tip4p();
    const double half = 0.5 * theta_rad();
    // Symmetric water: M at (0,0,qdist) when O at origin, H's at ±x, +z
    double xM = 0;
    double yM = 0;
    double zM = 0;
    const double s = std::sin(half);
    const double c = std::cos(half);
    p.compute_newsite(0, 0, 0, kROH * s, 0, kROH * c, -kROH * s, 0, kROH * c, xM, yM, zM);
    EXPECT_NEAR(xM, 0.0, 1e-12);
    EXPECT_NEAR(yM, 0.0, 1e-12);
    EXPECT_NEAR(zM, kQDist, 1e-10); // dual-gate geometry: OM = qdist
    const double om = std::sqrt(xM * xM + yM * yM + zM * zM);
    EXPECT_NEAR(om, kQDist, 1e-10);
}

TEST(PairLJCutTip4pCut, LaunchMatchesLammpsPinAtZeroListVersion)
{
    auto frame = tip4p_dimer();
    cpu::md::PairList pairs;
    pairs.inum = frame.nlocal();
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        pairs.ilist.push_back(i);
        pairs.firstneigh.push_back(static_cast<int>(pairs.neighbors.size()));
        pairs.numneigh.push_back(frame.nlocal() - i - 1);
        for (int j = i + 1; j < frame.nlocal(); ++j)
            pairs.neighbors.push_back(j);
    }
    pairs.total_pairs = static_cast<int>(pairs.neighbors.size());
    ASSERT_EQ(pairs.version, 0u);
    cpu::Context context;
    context.md.pair_list = &pairs;
    auto pair = make_tip4p();
    pair.build({context, frame});
    pair.launch({context, frame, 0, 0, true, true});
    EXPECT_NEAR(frame.meta.get(kEnergy), kPinE, 1e-8);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        EXPECT_NEAR(frame.span(kAtom_fx)[i], kPinFx[i], 1e-6);
        EXPECT_NEAR(frame.span(kAtom_fz)[i], kPinFz[i], 1e-6);
    }
    pair.destroy({context, frame});
}

namespace
{

/// Every-pair half list over `n` rows, stamped with `version`.
cpu::md::PairList all_pairs(int n, unsigned long long version)
{
    cpu::md::PairList pairs;
    pairs.inum = n;
    for (int i = 0; i < n; ++i)
    {
        pairs.ilist.push_back(i);
        pairs.firstneigh.push_back(static_cast<int>(pairs.neighbors.size()));
        pairs.numneigh.push_back(n - i - 1);
        for (int j = i + 1; j < n; ++j)
            pairs.neighbors.push_back(j);
    }
    pairs.total_pairs = static_cast<int>(pairs.neighbors.size());
    pairs.version = version;
    return pairs;
}

} // namespace

TEST(PairLJCutTip4pCut, LaunchResolvesHydrogenPartnersAfterRowReorder)
{
    // `atom_modify sort` renumbers rows at a rebuild and keeps the row count;
    // the cached O→H rows must be re-resolved from tags at that rebuild.
    auto frame = tip4p_dimer();
    cpu::Context context;
    auto pairs = all_pairs(frame.nlocal(), 0);
    context.md.pair_list = &pairs;
    auto pair = make_tip4p();
    pair.build({context, frame});
    pair.launch({context, frame, 0, 0, true, true});

    // Reverse the rows, republish the tag index (md::notify_sorted), rebuild.
    const cpu::Frame before = frame;
    for (int i = 0; i < 6; ++i)
        frame.copy_row_from(before, 5 - i, i);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
    for (int i = 0; i < 6; ++i)
        frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
    frame.meta.get(kEnergy) = 0;
    auto rebuilt = all_pairs(frame.nlocal(), 1);
    context.md.pair_list = &rebuilt;
    pair.launch({context, frame, 0, 1, true, true});

    EXPECT_NEAR(frame.meta.get(kEnergy), kPinE, 1e-8);
    for (int i = 0; i < 6; ++i)
    {
        const auto atom = frame.span(kAtom_tag)[i] - 1;
        EXPECT_NEAR(frame.span(kAtom_fx)[i], kPinFx[atom], 1e-6) << "tag " << atom + 1;
        EXPECT_NEAR(frame.span(kAtom_fz)[i], kPinFz[atom], 1e-6) << "tag " << atom + 1;
    }
    pair.destroy({context, frame});
}

TEST(PairLJCutTip4pCut, LaunchThroughNeighborListMatchesLammpsPin)
{
    cpu::Frame f = tip4p_dimer();
    run_eval(f, make_tip4p());
    const double E = f.meta.get(kEnergy);
    EXPECT_NEAR(E, kPinE, 1e-8) << "E=" << E;
    for (int i = 0; i < 6; ++i)
    {
        const auto atom = f.span(kAtom_tag)[i] - 1;
        ASSERT_GE(atom, 0);
        ASSERT_LT(atom, 6);
        EXPECT_NEAR(f.span(kAtom_fx)[i], kPinFx[atom], 1e-6) << "tag " << atom + 1;
        EXPECT_NEAR(f.span(kAtom_fy)[i], 0.0, 1e-10) << "tag " << atom + 1;
        EXPECT_NEAR(f.span(kAtom_fz)[i], kPinFz[atom], 1e-6) << "tag " << atom + 1;
    }
    // Newton III (total force)
    double fx = 0;
    double fy = 0;
    double fz = 0;
    for (int i = 0; i < 6; ++i)
    {
        fx += f.span(kAtom_fx)[i];
        fy += f.span(kAtom_fy)[i];
        fz += f.span(kAtom_fz)[i];
    }
    EXPECT_NEAR(fx, 0.0, 1e-10);
    EXPECT_NEAR(fy, 0.0, 1e-10);
    EXPECT_NEAR(fz, 0.0, 1e-10);
}

TEST(PairLJCutTip4pCut, ConstructorRejectsBadTheta)
{
    EXPECT_THROW(cpu::PairLJCutTip4pCut(0, 1, 0.15, 0.9572, 0.0, 0.01, 3.0, 10.0), std::invalid_argument);
}

TEST(PairLJCutTip4pCut, ConstructorRejectsNonpositiveCoulombCutoff)
{
    EXPECT_THROW(cpu::PairLJCutTip4pCut(0, 1, kQDist, kROH, theta_rad(), 0.01, 3.0, 10.0, 0.0), std::invalid_argument);
}

TEST(PairLJCutTip4pCut, DeclareGhostsReadsChargeAtStableFreshness)
{
    const cpu::PairLJCutTip4pCut tip4p{/*type_O=*/0,          /*type_H=*/1,
                                       /*qdist=*/0.15,
                                       /*r_oh=*/0.9572,       /*theta_hoh=*/1.82421813,
                                       /*epsilon_OO=*/0.0067,
                                       /*sigma_OO=*/3.1589,   /*cut_lj=*/9.0};
    pot_test::expect_declares_ghost_charge_read_at_stable_freshness(tip4p);
}

// ── Virial ───────────────────────────────────────────────────────────────
//
// The Coulomb force is measured between M sites and then redistributed onto
// O, H1, H2. Because the redistribution weights are exactly the barycentric
// weights that place M ( (1−α)x_O + (α/2)(x_H1 + x_H2) = x_M ), the virial of
// the three redistributed forces equals x_M ⊗ f — so the pair virial is the
// M-site separation times the M-site force, and using the O positions instead
// would be wrong. `atomic_virial` checks that from the forces alone, without
// knowing any of this.

namespace
{
constexpr double kVirThetaHOH = 1.82421813; // [rad] = 104.52°
constexpr double kVirEps = 0.006721;        // [eV] ≈ 0.155 kcal/mol
constexpr double kVirSigma = 3.15365;       // [Å]
constexpr double kVirCut = 25.0;            // [Å] — beyond the cluster diameter
constexpr double kVirBox = 100.0;           // [Å] — cutoff stays < L/2
constexpr int kNWater = 4;

/// @brief Four rigid TIP4P waters, deterministic centres and orientations.
///
/// Tags are consecutive per molecule (O = t, H = t+1, t+2) as the style
/// requires. Everything — centres, intramolecular geometry and the cell —
/// scales with λ, so the M site scales with it too (it is affine in the atom
/// positions) and the whole configuration is an affine image of λ = 1.
cpu::Frame water_cluster(double lambda)
{
    const double half = 0.5 * kVirThetaHOH;
    const double sh = std::sin(half);
    const double ch = std::cos(half);
    cpu::Frame f(3 * kNWater);
    for (int m = 0; m < kNWater; ++m)
    {
        const double a = 1.9 * m + 0.4;
        const double ox = 0.45 * (4.6 * std::sin(a) + 1.2 * std::cos(2.3 * a));
        const double oy = 0.45 * (4.6 * std::cos(1.7 * a) + 0.8 * std::sin(3.1 * a));
        const double oz = 0.45 * (4.6 * std::sin(2.3 * a + 0.7) + 1.1 * std::cos(a));
        const double phi = 0.83 * m + 0.21;
        const double psi = 0.57 * m + 1.13;
        auto rot = [&](double vx, double vy, double vz, double& rx, double& ry, double& rz) {
            const double x1 = std::cos(phi) * vx - std::sin(phi) * vy;
            const double y1 = std::sin(phi) * vx + std::cos(phi) * vy;
            rx = x1;
            ry = std::cos(psi) * y1 - std::sin(psi) * vz;
            rz = std::sin(psi) * y1 + std::cos(psi) * vz;
        };
        double h1x = 0;
        double h1y = 0;
        double h1z = 0;
        double h2x = 0;
        double h2y = 0;
        double h2z = 0;
        rot(kROH * sh, 0.0, kROH * ch, h1x, h1y, h1z);
        rot(-kROH * sh, 0.0, kROH * ch, h2x, h2y, h2z);

        const int iO = 3 * m;
        const double px[3] = {ox, ox + h1x, ox + h2x};
        const double py[3] = {oy, oy + h1y, oy + h2y};
        const double pz[3] = {oz, oz + h1z, oz + h2z};
        const int ty[3] = {0, 1, 1};
        const double mass[3] = {15.9994, 1.008, 1.008};
        const double q[3] = {kQO, kQH, kQH};
        for (int k = 0; k < 3; ++k)
        {
            f.span(kAtom_x)[iO + k] = lambda * px[k];
            f.span(kAtom_y)[iO + k] = lambda * py[k];
            f.span(kAtom_z)[iO + k] = lambda * pz[k];
            f.span(kAtom_type)[iO + k] = ty[k];
            f.span(kAtom_mass)[iO + k] = mass[k];
            f.span(kAtom_charge)[iO + k] = q[k];
            f.span(kAtom_tag)[iO + k] = iO + k + 1;
        }
    }
    f.box = cpu::Box::cubic(kVirBox * lambda);
    f.clear_tag_index();
    f.rebuild_tag_index(0, f.nlocal());
    for (int m = 0; m < kNWater; ++m)
    {
        const TagInt t = 3 * m + 1;
        f.add_bond(t, t + 1, 0);
        f.add_bond(t, t + 2, 0);
        f.add_angle(t + 1, t, t + 2, 0);
    }
    f.build_special_list();
    return f;
}

cpu::PairLJCutTip4pCut make_virial_tip4p()
{
    auto scaled = cpu::PairLJCutTip4pCut(/*type_O=*/0, /*type_H=*/1, kQDist, kROH, kVirThetaHOH, kVirEps, kVirSigma,
                                         kVirCut, kVirCut);
    scaled.set_special_bonds(0.0, 0.0, 0.0);
    return scaled;
}
} // namespace

TEST(PairLJCutTip4pCut, LaunchVirialMatchesRedistributedAtomicSum)
{
    cpu::Frame f = water_cluster(1.0);
    auto tip4p = make_virial_tip4p();
    double e = 0;
    pot_test::Voigt got;
    pot_test::run_style(tip4p, f, e, got);

    // Σ x ⊗ f is origin-independent only when the total force vanishes.
    double sfx = 0;
    double sfy = 0;
    double sfz = 0;
    for (int i = 0; i < 3 * kNWater; ++i)
    {
        sfx += f.span(kAtom_fx)[i];
        sfy += f.span(kAtom_fy)[i];
        sfz += f.span(kAtom_fz)[i];
    }
    EXPECT_NEAR(sfx, 0.0, 1e-12);
    EXPECT_NEAR(sfy, 0.0, 1e-12);
    EXPECT_NEAR(sfz, 0.0, 1e-12);

    const pot_test::Voigt want = pot_test::atomic_virial(f);
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(got.v[k], want.v[k], 1e-9 * std::max(1.0, std::fabs(want.v[k]))) << "Voigt component " << k;
    // Non-vacuity guard: the cluster virial is ~0.045 on the lj row
    // (qqrd2e = 1), the Coulomb part 14.4x below its metal value.
    EXPECT_GT(std::fabs(want.trace()), 0.01);
}

TEST(PairLJCutTip4pCut, LaunchVirialTraceIsMinusThreeVdEdV)
{
    // ~0.045 on the lj row
    pot_test::expect_virial_trace_is_minus_three_v_dedv([] { return make_virial_tip4p(); },
                                                        [](double l) { return water_cluster(l); }, 0.01);
}

TEST(PairLJCutTip4pCut, NeighborCutoffCoversBothSiteOffsetsAndLJ)
{
    EXPECT_DOUBLE_EQ(make_tip4p().neighbor_cutoff(), kCut + 2 * kQDist);
    const cpu::PairLJCutTip4pCut longer_lj{0, 1, kQDist, kROH, theta_rad(), eps_ev(), kSigma, kCut, 5};
    EXPECT_DOUBLE_EQ(longer_lj.neighbor_cutoff(), kCut);
    const cpu::PairLJCutTip4pCut default_coul{0, 1, kQDist, kROH, theta_rad(), eps_ev(), kSigma, 5};
    EXPECT_DOUBLE_EQ(default_coul.neighbor_cutoff(), 5 + 2 * kQDist);
}
