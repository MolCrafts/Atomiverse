/// @file tests/cpu/planewave/internal/test_nc_potential.cpp
/// @brief Unit tests of `cpu::pw::internal::NcPotentialData` (the owning
///        snapshot of an NC provider and its radial quadrature) and of
///        `assign_nc_species` (cpu/planewave/internal/nc_potential.h).
#include "atomiverse/core/pw_species.h"
#include "atomiverse/cpu/planewave/internal/nc_potential.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"

#include "cpu/planewave/internal/pw_test_helpers.h"
#include "support/data_path.h"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

using namespace ATV;
using namespace ATV::cpu::pw::internal;
using atv_test::planewave::SampledNc;

TEST(NcPotentialData, ConstructorAdmitsOnlyExplicitBareIonsWithoutMesh)
{
    NcPotentialData ion(cpu::pw::CoulombIon{118});
    EXPECT_TRUE(ion.bare_coulomb);
    EXPECT_EQ(ion.z_val, 118);
    EXPECT_TRUE(ion.r.empty());
    EXPECT_TRUE(ion.v_loc.empty());
    EXPECT_EQ(ion.n_proj(), 0);
    ion.bare_coulomb = false;
    EXPECT_THROW(ion.validate(), std::invalid_argument);
}

TEST(NcPotentialData, ValidateRejectsScreenedChargeOrPayloadOnBareIon)
{
    NcPotentialData ion(cpu::pw::CoulombIon{2});
    ion.z_val = 1;
    EXPECT_THROW(ion.validate(), std::invalid_argument);
    ion.z_val = 2;
    for (auto* field : {&ion.r, &ion.rab, &ion.v_loc, &ion.rho_atom, &ion.rho_core, &ion.d_ij, &ion.oc})
    {
        field->push_back(1);
        EXPECT_THROW(ion.validate(), std::invalid_argument);
        field->clear();
    }
    ion.kb.emplace_back();
    EXPECT_THROW(ion.validate(), std::invalid_argument);
    ion.kb.clear();
    ion.chi.emplace_back();
    EXPECT_THROW(ion.validate(), std::invalid_argument);
}

TEST(NcPotentialData, ConstructorSnapshotsRadialDataAndSamplesOneLocalBatch)
{
    SampledNc provider;
    const NcPotentialData snapshot(provider);
    EXPECT_EQ(provider.local_calls, 1);
    EXPECT_EQ(snapshot.atomic_number, 2);
    EXPECT_EQ(snapshot.z_val, 2);
    EXPECT_EQ(snapshot.kb[0].radial_points, 3u);
    EXPECT_DOUBLE_EQ(snapshot.v_loc[0], -2);
    provider.beta[1] = 200;
    provider.radius[1] = .25;
    provider.coupling[0] = 40;
    EXPECT_DOUBLE_EQ(snapshot.kb[0].beta[1], .5);
    EXPECT_DOUBLE_EQ(snapshot.r[1], .5);
    EXPECT_DOUBLE_EQ(snapshot.d_ij[0], .4);
    SampledNc cubic;
    cubic.projector[0].l = 3;
    EXPECT_EQ(NcPotentialData{cubic}.l_max, 3);
}

TEST(NcPotentialData, ConstructorSamplesUpfLocalPotentialOnItsOwnMesh)
{
    const auto path = atv_test::data_path("pw/Si_lda_nc.upf");
    cpu::pw::UpfPseudopotential potential(path.string());
    const auto view = potential.projectors();
    std::vector<AccReal> v(view.radius.size());
    std::vector<AccReal> dv(v.size());
    potential.local_r(view.radius, v, dv);
    // Snapshot is in physical Ha units and owns its data independently.
    const NcPotentialData snapshot(potential);
    EXPECT_EQ(snapshot.v_loc, v);
}

TEST(NcPotentialData, ConstructorRejectsInvalidViewsBeforeLocalCallback)
{
    SampledNc provider;
    provider.val = 3;
    EXPECT_THROW(NcPotentialData{provider}, std::invalid_argument);
    EXPECT_EQ(provider.local_calls, 0);
    provider.val = 2;
    provider.projector[0].l = 4;
    EXPECT_THROW(NcPotentialData{provider}, std::invalid_argument);
    provider.projector[0].l = 0;
    provider.coupling[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(NcPotentialData{provider}, std::invalid_argument);
    EXPECT_EQ(provider.local_calls, 0);
    provider.coupling[0] = .4;
    provider.incomplete = true;
    EXPECT_THROW(NcPotentialData{provider}, std::runtime_error);
    EXPECT_EQ(provider.local_calls, 1);
}

TEST(NcPotentialData, CutoffPointsEndsBeyondTenBohrRoundedDownToOdd)
{
    // QE readpp msh: 1-based index of the first r > 10 Bohr, made odd.
    NcPotentialData data;
    for (double r : {0., 4., 8., 9.5, 10., 10.5, 12., 14., 16.})
        data.r.push_back(r);
    EXPECT_EQ(data.cutoff_points(), 5u); // first r > 10 is point 6 -> 5
    data.r = {0, 4, 8, 10.5, 12};        // point 4 -> 3
    EXPECT_EQ(data.cutoff_points(), 3u);
    data.r = {0, 1, 2, 3, 4, 5}; // no point beyond: mesh, rounded
    EXPECT_EQ(data.cutoff_points(), 5u);
    data.r = {0, 1, 2, 3, 4, 5, 6};
    EXPECT_EQ(data.cutoff_points(), 7u);
}

TEST(NcPotentialData, IntegrateRadialUsesJacobianAndEvenEndpointCorrection)
{
    for (int n : {9, 10})
    {
        NcPotentialData upf;
        upf.r.resize(n);
        upf.rab.assign(n, 0.125);
        std::vector<AccReal> quadratic(n);
        for (int i = 0; i < n; ++i)
        {
            upf.r[i] = 0.125 * i;
            quadratic[i] = upf.r[i] * upf.r[i];
        }
        const double end = upf.r.back();
        EXPECT_NEAR(upf.integrate_radial(quadratic), end * end * end / 3, 1e-13);
        // A declared compact projector domain uses its own last-point rule.
        const double prefix_end = upf.r[n - 2];
        EXPECT_NEAR(upf.integrate_radial(std::span<const AccReal>(quadratic).first(n - 1)),
                    prefix_end * prefix_end * prefix_end / 3, 1e-13);
    }
}

TEST(NcPotentialData, IntegrateRadialIsFourthOrderOnLogMesh)
{
    // r=exp(t), r in [1,2]. Integral r^4 dr = 31/5. The mapped
    // integrand exp(5t) has nonvanishing endpoint derivatives, so the
    // composite Simpson error is O(dt^4).
    std::vector<double> errors;
    for (int n : {33, 65, 129})
    {
        NcPotentialData upf;
        upf.r.resize(n);
        upf.rab.resize(n);
        std::vector<AccReal> values(n);
        const double dt = std::numbers::ln2 / (n - 1);
        for (int i = 0; i < n; ++i)
        {
            const double r = std::exp(i * dt);
            upf.r[i] = r;
            upf.rab[i] = r * dt;
            values[i] = std::pow(r, 4);
        }
        errors.push_back(std::abs(upf.integrate_radial(values) - 31.0 / 5));
    }
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_GT(errors[i] / errors[i + 1], 12.0);
        EXPECT_LT(errors[i] / errors[i + 1], 20.0);
    }
}

TEST(NcPotentialData, IntegrateRadialRejectsMissingInvalidOrUnorderedData)
{
    NcPotentialData upf;
    upf.r = {0, 0.5, 1};
    std::vector<AccReal> values{1, 1, 1};
    EXPECT_THROW((void)upf.integrate_radial(values), std::invalid_argument);
    upf.rab = {0.5, 0.5, 0.5};
    EXPECT_THROW((void)upf.integrate_radial(std::span<const AccReal>(values).first(2)), std::invalid_argument);
    values[1] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)upf.integrate_radial(values), std::invalid_argument);
    values[1] = 1;
    upf.rab[1] = 0;
    EXPECT_THROW((void)upf.integrate_radial(values), std::invalid_argument);
    upf.rab[1] = 0.5;
    upf.r[2] = 0.5;
    EXPECT_THROW((void)upf.integrate_radial(values), std::invalid_argument);
}

TEST(NcPotential, AssignNcSpeciesAssignsChargesByAtomicNumberInFrameOrder)
{
    const auto helium = std::make_shared<SampledNc>();
    const auto hydrogen = std::make_shared<SampledNc>();
    hydrogen->z = hydrogen->val = 1;
    const std::vector<std::shared_ptr<const electronic::NormConservingPotential>> providers{helium, hydrogen};
    cpu::Frame frame(3);
    auto z = frame.span(kAtom_atomic_number);
    z[0] = 1;
    z[1] = 2;
    z[2] = 1;
    const auto assigned = assign_nc_species(frame, providers);
    EXPECT_EQ(assigned.atom_species, (std::vector<std::size_t>{1, 0, 1}));
    EXPECT_EQ(assigned.ionic_charges, (std::vector<AccReal>{1, 2, 1}));
    EXPECT_EQ(assigned.n_elec, 4);
    EXPECT_THROW(assign_nc_species(frame, NcProviders(providers).first(1)), std::invalid_argument);

    const std::vector<std::shared_ptr<const electronic::NormConservingPotential>> duplicates{helium, hydrogen, helium};
    EXPECT_THROW(assign_nc_species(frame, duplicates), std::invalid_argument);
    const cpu::Frame empty;
    EXPECT_THROW(assign_nc_species(empty, providers), std::invalid_argument);
    EXPECT_EQ(helium->local_calls, 0);
    EXPECT_EQ(hydrogen->local_calls, 0);
}

TEST(NcPotential, AssignNcSpeciesUsesSelectedValenceForLiveAndCachedProviders)
{
    auto a = std::make_shared<SampledNc>();
    auto b = std::make_shared<SampledNc>();
    b->val = 1;
    const std::vector<std::shared_ptr<const electronic::NormConservingPotential>> live{a, b};
    const std::vector<std::shared_ptr<const NcPotentialData>> cached{std::make_shared<NcPotentialData>(*a),
                                                                     std::make_shared<NcPotentialData>(*b)};
    cpu::Frame frame(3);
    frame.block("atoms").insert(kAtomPwSpecies.key,
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    auto check = [&](const auto& providers) {
        auto slots = frame.span(kAtomPwSpecies);
        for (int i = 0; i < 3; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = 2;
            frame.span(kAtom_type)[i] = 9;
            slots[i] = i % 2;
        }
        auto c = assign_nc_species(frame, providers);
        EXPECT_EQ(c.atom_species, (std::vector<std::size_t>{0, 1, 0}));
        EXPECT_EQ(c.ionic_charges, (std::vector<AccReal>{2, 1, 2}));
        EXPECT_EQ(c.n_elec, 5);
        std::swap(slots[0], slots[1]);
        EXPECT_EQ(assign_nc_species(frame, providers).ionic_charges, (std::vector<AccReal>{1, 2, 2}));
        for (int invalid : {-1, 2})
        {
            slots[0] = invalid;
            EXPECT_THROW(assign_nc_species(frame, providers), std::invalid_argument);
        }
        slots[0] = 0;
        frame.span(kAtom_atomic_number)[0] = 1;
        EXPECT_THROW(assign_nc_species(frame, providers), std::invalid_argument);
    };
    check(live);
    check(cached);
}
