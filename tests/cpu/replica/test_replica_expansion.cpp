/// @file tests/cpu/replica/test_replica_expansion.cpp
/// @brief Unit tests of band geometry and independent replica storage.

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/replica/internal/prescribed_band.h"
#include "atomiverse/cpu/replica/replica_expansion.h"

using namespace ATV;

namespace
{

cpu::Frame two_atoms(double x0, double x1)
{
    cpu::Frame f(2);
    f.span(ATV::kAtom_x)[0] = x0;
    f.span(ATV::kAtom_y)[0] = 0.0;
    f.span(ATV::kAtom_z)[0] = 0.0;
    f.span(ATV::kAtom_x)[1] = x1;
    f.span(ATV::kAtom_y)[1] = 0.0;
    f.span(ATV::kAtom_z)[1] = 0.0;
    f.span(ATV::kAtom_mass)[0] = f.span(ATV::kAtom_mass)[1] = 1.0;
    f.span(ATV::kAtom_type)[0] = f.span(ATV::kAtom_type)[1] = 1;
    f.span(kAtom_tag)[0] = 41;
    f.span(kAtom_tag)[1] = 7;
    f.span(kAtom_fx)[0] = 9;
    f.box = ATV::cpu::Box::cubic(20.0);
    return f;
}

} // namespace

/// Linear interpolation puts image k at a fraction k/(N-1) of the way to the product.
TEST(LinearInterpolation, ExpandPlacesImagesAlongTheChord)
{
    cpu::Frame initial = two_atoms(0.0, 1.0);
    cpu::Frame final_state = two_atoms(0.0, 5.0); // atom 1 travels 4 A

    cpu::LinearInterpolation expand{final_state, 5};
    auto reps = expand.expand(initial);

    ASSERT_EQ(reps.size(), 5u);
    for (int k = 0; k < 5; ++k)
    {
        EXPECT_EQ(reps[k].frame.span(kAtom_tag)[0], 41);
        EXPECT_EQ(reps[k].frame.span(kAtom_tag)[1], 7);
        EXPECT_EQ(reps[k].frame.span(kAtom_fx)[0], 9);
        reps[k].frame.span(kAtom_fx)[0] = k;
        const double t = static_cast<double>(k) / 4.0;
        EXPECT_NEAR(reps[k].frame.span(ATV::kAtom_x)[1], 1.0 + t * 4.0, 1e-12);
        EXPECT_NEAR(reps[k].frame.span(ATV::kAtom_x)[0], 0.0, 1e-12) << "the fixed atom moved";
        // The replica's parameter IS its position along the path.
        EXPECT_NEAR(reps[k].parameter, t, 1e-12);
    }
    // The endpoints are exactly the endpoints — not an interpolation of them.
    EXPECT_NEAR(reps[0].frame.span(ATV::kAtom_x)[1], 1.0, 1e-14);
    EXPECT_NEAR(reps[4].frame.span(ATV::kAtom_x)[1], 5.0, 1e-14);
}

/// A band of two images has nothing between the endpoints to relax.
TEST(LinearInterpolation, ConstructorRejectsFewerThanThreeImages)
{
    cpu::Frame f = two_atoms(0.0, 1.0);
    EXPECT_THROW(cpu::LinearInterpolation(f, 2), std::invalid_argument);
}

/// A band between different systems is not a band.
TEST(LinearInterpolation, ExpandRejectsAtomCountMismatch)
{
    cpu::Frame initial = two_atoms(0.0, 1.0);
    cpu::Frame final_state(3);
    final_state.box = ATV::cpu::Box::cubic(20.0);
    cpu::LinearInterpolation expand{final_state, 4};
    EXPECT_THROW((void)expand.expand(initial), std::invalid_argument);
}

/// IdentityReplication is the PIMD/REMD shape: N copies, each with its own parameter.
/// It ships with no in-tree user — it is the evidence that ReplicaExpansion is a real
/// strategy and not an NEB constructor in disguise.
TEST(IdentityReplication, ExpandCopiesGeometryAndTagsParameters)
{
    cpu::Frame initial = two_atoms(0.0, 1.0);
    cpu::IdentityReplication expand{{300.0, 350.0, 400.0, 450.0}}; // a temperature ladder

    auto reps = expand.expand(initial);
    ASSERT_EQ(reps.size(), 4u);
    EXPECT_EQ(expand.n_replicas(), 4);
    for (auto& r : reps)
    {
        EXPECT_EQ(r.frame.span(kAtom_tag)[0], 41);
        EXPECT_EQ(r.frame.span(kAtom_tag)[1], 7);
        EXPECT_EQ(r.frame.span(kAtom_fx)[0], 9);
        r.frame.span(kAtom_fx)[0] = 0;
        EXPECT_NEAR(r.frame.span(ATV::kAtom_x)[1], 1.0, 1e-14) << "identity replication changed the "
                                                                  "geometry";
    }
    EXPECT_NEAR(reps[0].parameter, 300.0, 1e-12);
    EXPECT_NEAR(reps[3].parameter, 450.0, 1e-12);
}

/// The parameter list's length IS the replica count — you cannot ask for 8 replicas and
/// hand over 7 temperatures, because there is no separate count to disagree with.
TEST(IdentityReplication, ConstructorRejectsFewerThanTwoParameters)
{
    EXPECT_THROW(cpu::IdentityReplication(std::vector<double>{300.0}), std::invalid_argument);
}

/// Frame in, Frame out: collapse selects the highest-energy image (the saddle).
TEST(LinearInterpolation, CollapseSelectsHighestEnergyImage)
{
    cpu::Frame initial = two_atoms(0.0, 1.0);
    cpu::Frame final_state = two_atoms(0.0, 5.0);
    cpu::LinearInterpolation expand{final_state, 5};

    auto reps = expand.expand(initial);
    reps[0].frame.meta.get(ATV::kEnergy) = -1.0;
    reps[1].frame.meta.get(ATV::kEnergy) = 0.5;
    reps[2].frame.meta.get(ATV::kEnergy) = 2.5; // the barrier top
    reps[3].frame.meta.get(ATV::kEnergy) = 0.7;
    reps[4].frame.meta.get(ATV::kEnergy) = -1.2;

    cpu::Frame out = two_atoms(0.0, 0.0);
    expand.collapse(reps, out);

    EXPECT_NEAR(out.span(ATV::kAtom_x)[1], reps[2].frame.span(ATV::kAtom_x)[1], 1e-14);
    EXPECT_NEAR(out.meta.get(ATV::kEnergy), 2.5, 1e-14);
}

TEST(LinearInterpolation, CollapseKeepsFirstEndpointOnTie)
{
    auto initial = two_atoms(0.0, 1.0);
    cpu::LinearInterpolation expansion{two_atoms(0.0, 5.0), 3};
    auto images = expansion.expand(initial);
    images[0].frame.meta.get(kEnergy) = 2.0;
    images[1].frame.meta.get(kEnergy) = 1.0;
    images[2].frame.meta.get(kEnergy) = 2.0;

    auto out = two_atoms(0.0, -1.0);
    expansion.collapse(images, out);
    EXPECT_EQ(out.span(kAtom_x)[1], 1.0);
    EXPECT_EQ(out.meta.get(kEnergy), 2.0);
}

TEST(IdentityReplication, CollapseCopiesFirstGeometryAndMetadataOnly)
{
    auto out = two_atoms(0.0, 1.0);
    out.span(kAtom_fx)[0] = 7;
    out.span(kAtom_vx)[0] = 9;
    cpu::IdentityReplication expansion{{300, 350}};
    auto images = expansion.expand(out);
    auto& first = images[0].frame;
    first.span(kAtom_x)[1] = 3;
    first.span(kAtom_fx)[0] = 4;
    first.span(kAtom_vx)[0] = 5;
    first.box = cpu::Box::cubic(10);
    first.meta.get(kEnergy) = 1;
    images[1].frame.meta.get(kEnergy) = 2;

    expansion.collapse(images, out);
    EXPECT_EQ(out.span(kAtom_x)[1], 3);
    EXPECT_EQ(out.meta.get(kEnergy), 1);
    EXPECT_EQ(out.span(kAtom_fx)[0], 7);
    EXPECT_EQ(out.span(kAtom_vx)[0], 9);
    EXPECT_EQ(out.box.volume(), 8000);
}

TEST(PrescribedBand, ExpandCopiesOnlyCoordinatesInOrdinalOrder)
{
    auto initial = two_atoms(0, 1);
    std::vector tail{two_atoms(0, 1), two_atoms(0, 3)};
    tail[0].span(kAtom_y)[1] = 0.75;
    tail[0].span(kAtom_z)[0] = -0.125;
    tail[0].span(kAtom_mass)[0] = 10;
    cpu::internal::PrescribedBand band(initial, tail);
    auto images = band.expand(initial);
    ASSERT_EQ(images.size(), 3u);
    for (int i = 0; i < 3; ++i)
    {
        const auto& source = i == 0 ? initial : tail[i - 1];
        EXPECT_EQ(images[i].parameter, 0.5 * i);
        EXPECT_EQ(images[i].frame.span(kAtom_mass)[0], 1);
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            for (int j = 0; j < 2; ++j)
                EXPECT_EQ(images[i].frame.span(key)[j], source.span(key)[j]);
        }
    }
    images[1].frame.span(kAtom_y)[1] = 8;
    EXPECT_EQ(tail[0].span(kAtom_y)[1], 0.75);
    EXPECT_EQ(images[0].frame.span(kAtom_y)[1], 0);
    EXPECT_EQ(images[2].frame.span(kAtom_y)[1], 0);
}

TEST(PrescribedBand, ConstructorRejectsInvalidDimensions)
{
    auto initial = two_atoms(0, 1);
    std::vector tail{two_atoms(0, 2)};
    EXPECT_THROW(cpu::internal::PrescribedBand(initial, tail), std::invalid_argument);
    tail.emplace_back(3);
    EXPECT_THROW(cpu::internal::PrescribedBand(initial, tail), std::invalid_argument);
}

TEST(PrescribedBand, ConstructorRejectsCoincidentNeighbors)
{
    auto initial = two_atoms(0, 1);
    std::vector tail{two_atoms(0, 2), two_atoms(0, 2)};
    EXPECT_THROW(cpu::internal::PrescribedBand(initial, tail), std::invalid_argument);
}

TEST(PrescribedBand, CollapseSelectsHighestEnergy)
{
    auto initial = two_atoms(0, 1);
    std::vector tail{two_atoms(0, 2), two_atoms(0, 3)};
    cpu::internal::PrescribedBand band(initial, tail);
    auto images = band.expand(initial);
    images[0].frame.meta.get(kEnergy) = -1;
    images[1].frame.meta.get(kEnergy) = 2;
    images[2].frame.meta.get(kEnergy) = 1;
    band.collapse(images, initial);
    EXPECT_EQ(initial.span(kAtom_x)[1], 2);
    EXPECT_EQ(initial.meta.get(kEnergy), 2);
}

TEST(LinearInterpolation, ExpandCopiesFixedBitsAndExactEndpoints)
{
    auto start = two_atoms(0.1, -0.);
    start.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    start.span(minimizer::kAtomFixed)[0] = 1;
    start.span(kAtom_y)[0] = -0.;
    auto end = start;
    end.span(kAtom_x)[1] = 3;
    end.span(kAtom_z)[1] = -0.;
    const auto images = cpu::LinearInterpolation(end, 8).expand(start);
    for (const auto& image : images)
    {
        using Bits = std::array<std::byte, sizeof(StorageReal)>;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            EXPECT_EQ(std::bit_cast<Bits>(image.frame.span(key)[0]), std::bit_cast<Bits>(start.span(key)[0]));
    }
    EXPECT_TRUE(std::signbit(images.front().frame.span(kAtom_x)[1]));
    EXPECT_TRUE(std::signbit(images.back().frame.span(kAtom_z)[1]));
}

TEST(LinearInterpolation, ExpandRejectsInconsistentLocks)
{
    auto a = two_atoms(0, 1);
    a.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    a.span(minimizer::kAtomFixed)[0] = 1;
    auto b = a;
    b.span(kAtom_x)[0] = -0.;
    EXPECT_THROW((void)cpu::LinearInterpolation(b, 3).expand(a), std::invalid_argument);
    b.span(minimizer::kAtomFixed)[0] = 0;
    b.span(minimizer::kAtomFixed)[1] = 1;
    EXPECT_THROW((void)cpu::LinearInterpolation(b, 3).expand(a), std::invalid_argument);
    a.span(minimizer::kAtomFixed)[1] = 1;
    EXPECT_THROW((void)cpu::LinearInterpolation(a, 3).expand(a), std::invalid_argument);
    a.span(minimizer::kAtomFixed)[1] = 2;
    EXPECT_THROW((void)cpu::LinearInterpolation(a, 3).expand(a), std::invalid_argument);
    a.span(minimizer::kAtomFixed)[1] = 0;
    a.blocks.emplace("fixed_axes", cpu::Block(1));
    EXPECT_THROW((void)cpu::LinearInterpolation(a, 3).expand(a), std::invalid_argument);
}
