/// @file tests/cpu/frame/test_molpy_exchange.cpp
/// @brief Unit tests of the molpy boundary of cpu/frame/molpy_exchange.h:
///        `cpu::from_molpy` / `from_molpy_for_run` (materialize a molpy.Frame)
///        and `cpu::to_molpy` (write back).
///
/// The `to_molpy` field contract: x/v/f/charge,
/// image (ImageInt = i32 ix/iy/iz, exact both ways), tag (TagInt -> i32
/// checked narrowing, overflow throws), the box (a barostat makes the cell an
/// output) and typed metadata ARE written back, except a column the source
/// lacks and no one computed; type / mass / topology are
/// static run inputs and keep their pre-materialize molpy values.

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/pw_species.h"
#include "atomiverse/cpu/frame/body_id.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/hirshfeld_ratio.h"
#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/frame/point_dipole.h"
#include "atomiverse/cpu/multiscale/qm_mask.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/molpy.hpp"

using ATV::cpu::Frame;
using ATV::cpu::from_molpy;
using ATV::cpu::to_molpy;

namespace
{
// A molpy endpoint is a zero-based atom row even when tags are sparse.
auto tagged_chain()
{
    auto fr = molrs::frame_new();
    const double zeros[4]{};
    for (const auto* axis : {"x", "y", "z"})
        molrs::frame_set_column_f64(*fr, "atoms", axis, {zeros, 4});
    const std::int32_t tags[]{80, 4, 91, 17};
    molrs::frame_set_column_i32(*fr, "atoms", "tag", {tags, 4});
    molrs::KeyedMetaValue units{};
    units.key = "units_style";
    units.dtype = molrs::MetaType::String;
    units.string_value = "real";
    molrs::frame_set_meta(*fr, std::move(units));
    return fr;
}

void column(molrs::FrameRef& fr, const char* block, const char* key, std::initializer_list<std::uint64_t> rows)
{
    molrs::frame_set_column_u64(fr, block, key, {rows.begin(), rows.size()});
}

TEST(MolpyExchange, MaterializePreservesHirshfeldRatiosOnlyWhenSupplied)
{
    using namespace ATV::cpu;
    auto fr = tagged_chain();
    const double ratios[]{0.75, 1, 0.35, 0.81};
    molrs::frame_set_column_f64(*fr, "atoms", "hirshfeld_ratio", {ratios, 4});
    internal::GeometryStorage storage;
    internal::AtomViews views;
    views.storage = &storage;
    views.direct_bonded = true;
    const std::int32_t tags[]{80, 4, 91, 17};
    views.integer.emplace("tag", tags);
    auto read = [&] {
        return internal::materialize(*fr, internal::EmptyHost::reject, {}, "real", {}, internal::FixedAtoms::reject,
                                     internal::SpecialList::build, false, views);
    };
    auto frame = read();
    EXPECT_FALSE(storage.reusable);
    const auto converted = ATV::units::convert(frame, "electronic");
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(converted.span(kAtomHirshfeldRatio)[i], ratios[i]);
    fr = tagged_chain();
    internal::refresh_geometry(*fr, frame);
    EXPECT_FALSE(frame.has("atoms", "hirshfeld_ratio"));
}

TEST(MolpyExchange, FromMolpyRejectsIntegerHirshfeldRatios)
{
    auto fr = tagged_chain();
    column(*fr, "atoms", "hirshfeld_ratio", {1, 1, 1, 1});
    EXPECT_THROW(from_molpy(*fr), std::runtime_error);
}

TEST(MolpyExchange, FromMolpyRejectsIncompleteMomentComponents)
{
    auto fr = tagged_chain();
    const double data[]{1, 2, 3, 4};
    for (const char* key : {"muy", "muz"})
        molrs::frame_set_column_f64(*fr, "atoms", key, {data, 4});
    EXPECT_THROW(from_molpy(*fr), std::runtime_error);
}

TEST(MolpyExchange, ToMolpyPreservesPointVectorsByTagAfterSorting)
{
    using namespace ATV::cpu;
    auto fr = tagged_chain();
    const double data[] = {1, 2, 3, 4};
    for (const char* key : {"mux", "muy", "muz", "tqx", "tqy", "tqz"})
        molrs::frame_set_column_f64(*fr, "atoms", key, {data, 4});
    auto work = from_molpy(*fr);
    const ATV::TagInt order[] = {17, 91, 4, 80};
    ASSERT_TRUE(work.restore_import_order(order, 4));
    to_molpy(work, *fr);
    for (const char* key : {"mux", "muy", "muz", "tqx", "tqy", "tqz"})
    {
        const auto values = molrs::frame_column_f64(*fr, "atoms", key);
        ASSERT_EQ(values.size(), 4u);
        for (int i = 0; i < 4; ++i)
            EXPECT_EQ(values[i], 4 - i);
    }
}

TEST(MolpyExchange, RefreshGeometryStagesCoordinatesWithoutReplacingPositions)
{
    auto fr = tagged_chain();
    auto frame = from_molpy(*fr);
    const double x[]{1, 2, 3, 4};
    const double y[]{5, 6, 7, 8};
    const double z[]{9, 10, 11, 12};
    molrs::frame_set_column_f64(*fr, "atoms", "x", {x, 4});
    molrs::frame_set_column_f64(*fr, "atoms", "y", {y, 4});
    molrs::frame_set_column_f64(*fr, "atoms", "z", {z, 4});
    std::array<ATV::StorageReal, 12> staging{};
    ATV::cpu::internal::refresh_geometry(*fr, frame, staging);
    for (int i = 0; i < 4; ++i)
    {
        EXPECT_EQ(staging[i], x[i]);
        EXPECT_EQ(staging[4 + i], y[i]);
        EXPECT_EQ(staging[8 + i], z[i]);
        for (auto key : {ATV::kAtom_x, ATV::kAtom_y, ATV::kAtom_z})
            EXPECT_EQ(frame.span(key)[i], 0);
    }
}

TEST(MolpyExchange, MaterializePreservesOptInQmMaskAcrossUnitConversion)
{
    using namespace ATV::cpu;
    auto fr = tagged_chain();
    column(*fr, "atoms", "qm", {1, 0, 1, 0});
    EXPECT_THROW(from_molpy(*fr), std::runtime_error);
    auto work = internal::materialize(*fr, internal::EmptyHost::reject, {}, "metal", {}, internal::FixedAtoms::reject,
                                      internal::SpecialList::build, true);
    EXPECT_EQ(ATV::units::frame_profile(work), "metal");
    ASSERT_TRUE(work.has("atoms", "qm"));
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(work.span(kAtomQm)[i], 1 - i % 2);
}

TEST(MolpyExchange, MaterializeImportsFixedOnlyForMinimization)
{
    using namespace ATV::cpu;
    auto fr = tagged_chain();
    auto read = [&] {
        return internal::materialize(*fr, internal::EmptyHost::reject, {}, "metal", {},
                                     internal::FixedAtoms::import_mask);
    };
    EXPECT_FALSE(read().has("atoms", "fixed"));
    std::int32_t mask[]{1, 0, 0, 1};
    molrs::frame_set_column_i32(*fr, "atoms", "fixed", {mask, 4});
    EXPECT_THROW(from_molpy(*fr), std::runtime_error);
    auto work = read();
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(work.span(ATV::minimizer::kAtomFixed)[i], mask[i]);
    mask[2] = 2;
    molrs::frame_set_column_i32(*fr, "atoms", "fixed", {mask, 4});
    EXPECT_THROW(read(), std::invalid_argument);
    auto malformed = tagged_chain();
    column(*malformed, "atoms", "fixed", {1, 0, 0, 1});
    EXPECT_THROW(internal::materialize(*malformed, internal::EmptyHost::reject, {}, "real", {},
                                       internal::FixedAtoms::import_mask),
                 std::runtime_error);
}

TEST(MolpyExchange, MaterializeKeepsIndependentFixedAndQmMasks)
{
    using namespace ATV::cpu;
    auto fr = tagged_chain();
    column(*fr, "atoms", "qm", {1, 0, 1, 0});
    std::int32_t fixed[]{1, 0, 0, 1};
    molrs::frame_set_column_i32(*fr, "atoms", "fixed", {fixed, 4});
    auto work = internal::materialize(*fr, internal::EmptyHost::reject, {}, "metal", {},
                                      internal::FixedAtoms::import_mask, internal::SpecialList::build, true);
    for (int i = 0; i < 4; ++i)
    {
        EXPECT_EQ(work.span(kAtomQm)[i], 1 - i % 2);
        EXPECT_EQ(work.span(ATV::minimizer::kAtomFixed)[i], fixed[i]);
    }
}

TEST(MolpyExchange, MaterializeChecksDonatedIndexAgainstCurrentRows)
{
    using namespace ATV::cpu;
    using enum internal::EmptyHost;
    auto fr = tagged_chain();
    TagIndex index{{80, 0}, {4, 1}, {91, 2}, {17, 3}};
    const auto* node = &index.at(91);
    auto first = internal::materialize(*fr, reject, std::move(index), "real");
    EXPECT_EQ(&first.meta.get(kTagIndex).at(91), node);

    std::int32_t tags[]{80, 4, 17, 91};
    molrs::frame_set_column_i32(*fr, "atoms", "tag", {tags, 4});
    auto second = internal::materialize(*fr, reject, std::move(first.meta.get(kTagIndex)), "metal");
    EXPECT_EQ(second.meta.get(kTagIndex).at(91), 3);
    EXPECT_EQ(ATV::units::frame_profile(second), "metal");

    tags[3] = 17;
    molrs::frame_set_column_i32(*fr, "atoms", "tag", {tags, 4});
    EXPECT_THROW(internal::materialize(*fr, reject, std::move(second.meta.get(kTagIndex))), std::runtime_error);
}

TEST(MolpyExchange, MaterializeOmitsOnlySpecialShellsForBondedForces)
{
    using namespace ATV;
    auto fr = tagged_chain();
    column(*fr, "bonds", "atomi", {0});
    column(*fr, "bonds", "atomj", {2});
    column(*fr, "bonds", "type_id", {5});
    const auto f = cpu::internal::materialize(*fr, cpu::internal::EmptyHost::reject, {}, "real", {},
                                              cpu::internal::FixedAtoms::reject, cpu::internal::SpecialList::omit);
    EXPECT_EQ(f.meta.get(kMaxSpecial), 0);
    ASSERT_EQ(f.span(kAtom_num_bond)[0], 1);
    EXPECT_EQ(f.span(kAtom_bond_atom)(0, 0), 91);
    EXPECT_EQ(f.span(kAtom_bond_type)(0, 0), 5);
}

TEST(MolpyExchange, FromMolpyPreservesAngleOrderWithinEachCenter)
{
    using namespace ATV;
    auto fr = tagged_chain();
    column(*fr, "angles", "atomi", {3, 1, 0});
    column(*fr, "angles", "atomj", {1, 0, 1});
    column(*fr, "angles", "atomk", {0, 2, 3});
    column(*fr, "angles", "type_id", {9, 7, 5});
    const auto f = cpu::from_molpy(*fr);
    ASSERT_TRUE(f.has_bonded());
    ASSERT_EQ(f.meta.get(kAnglePerAtom), 2);
    ASSERT_EQ(f.span(kAtom_num_angle)[0], 1);
    ASSERT_EQ(f.span(kAtom_num_angle)[1], 2);
    EXPECT_EQ(f.span(kAtom_angle_type)(0, 0), 7);
    EXPECT_EQ(f.span(kAtom_angle_atom)(0, 0), 4);
    EXPECT_EQ(f.span(kAtom_angle_atom)(0, 1), 91);
    EXPECT_EQ(f.span(kAtom_angle_type)(1, 0), 9);
    EXPECT_EQ(f.span(kAtom_angle_type)(1, 1), 5);
    const std::array<TagInt, 4> partners{17, 80, 80, 17};
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(f.span(kAtom_angle_atom)(1, i), partners[i]);
}

TEST(MolpyExchange, FromMolpyPreservesQuartetOrderWithinEachOwner)
{
    using namespace ATV;
    auto fr = tagged_chain();
    column(*fr, "dihedrals", "atomi", {3, 1, 0});
    column(*fr, "dihedrals", "atomj", {1, 0, 1});
    column(*fr, "dihedrals", "atomk", {0, 2, 3});
    column(*fr, "dihedrals", "atoml", {2, 3, 2});
    column(*fr, "dihedrals", "type_id", {9, 7, 5});
    column(*fr, "impropers", "atomi", {2, 0, 1});
    column(*fr, "impropers", "atomj", {0, 3, 0});
    column(*fr, "impropers", "atomk", {1, 1, 3});
    column(*fr, "impropers", "atoml", {3, 2, 2});
    column(*fr, "impropers", "type_id", {8, 6, 4});
    const auto f = cpu::from_molpy(*fr);
    ASSERT_TRUE(f.has_bonded());
    ASSERT_EQ(f.span(kAtom_num_dihedral)[0], 1);
    ASSERT_EQ(f.span(kAtom_num_dihedral)[1], 2);
    EXPECT_EQ(f.span(kAtom_dihedral_type)(0, 0), 7);
    EXPECT_EQ(f.span(kAtom_dihedral_type)(1, 0), 9);
    EXPECT_EQ(f.span(kAtom_dihedral_type)(1, 1), 5);
    const std::array<TagInt, 6> partners{17, 80, 91, 80, 17, 91};
    for (int i = 0; i < 6; ++i)
        EXPECT_EQ(f.span(kAtom_dihedral_atom)(1, i), partners[i]);
    ASSERT_EQ(f.span(kAtom_num_improper)[0], 2);
    ASSERT_EQ(f.span(kAtom_num_improper)[3], 1);
    EXPECT_EQ(f.span(kAtom_improper_type)(0, 0), 8);
    EXPECT_EQ(f.span(kAtom_improper_type)(0, 1), 4);
    EXPECT_EQ(f.span(kAtom_improper_type)(3, 0), 6);
    const std::array<TagInt, 6> improper_partners{91, 4, 17, 4, 17, 91};
    for (int i = 0; i < 6; ++i)
        EXPECT_EQ(f.span(kAtom_improper_atom)(0, i), improper_partners[i]);
}

TEST(MolpyExchange, FromMolpyResolvesSparseTags)
{
    using namespace ATV;
    auto fr = tagged_chain();
    column(*fr, "bonds", "atomi", {0, 1, 2});
    column(*fr, "bonds", "atomj", {1, 2, 3});
    column(*fr, "bonds", "type_id", {5, 6, 7});
    for (const auto* block : {"angles", "dihedrals", "impropers"})
    {
        column(*fr, block, "atomi", {3});
        column(*fr, block, "atomj", {1});
        column(*fr, block, "atomk", {0});
        if (std::string_view(block) != "angles")
            column(*fr, block, "atoml", {2});
        column(*fr, block, "type_id", {9});
    }
    const auto f = cpu::from_molpy(*fr);
    ASSERT_TRUE(f.has_bonded());
    const std::array<TagInt, 4> tags{80, 4, 91, 17};
    for (int i = 0; i < 4; ++i)
    {
        EXPECT_EQ(f.span(kAtom_tag)[i], tags[i]);
        ASSERT_EQ(f.span(kAtom_num_bond)[i], i < 3 ? 1 : 0);
        if (i < 3)
        {
            EXPECT_EQ(f.span(kAtom_bond_atom)(i, 0), tags[i + 1]);
            EXPECT_EQ(f.span(kAtom_bond_type)(i, 0), i + 5);
        }
        EXPECT_EQ(f.span(kAtom_num_angle)[i], i == 1);
        EXPECT_EQ(f.span(kAtom_num_dihedral)[i], i == 1);
        EXPECT_EQ(f.span(kAtom_num_improper)[i], i == 1);
        int begin = 0;
        for (int depth = 1; depth <= 3; ++depth)
        {
            std::set<TagInt> expected;
            for (int j = 0; j < 4; ++j)
            {
                if (std::abs(i - j) == depth)
                    expected.insert(tags[j]);
            }
            const int end = f.span(kAtom_nspecial)(i, depth - 1);
            ASSERT_EQ(end - begin, expected.size());
            for (; begin < end; ++begin)
                EXPECT_EQ(expected.erase(f.span(kAtom_special)(i, begin)), 1u);
        }
    }
    EXPECT_EQ(f.span(kAtom_angle_atom)(1, 0), 17);
    EXPECT_EQ(f.span(kAtom_angle_atom)(1, 1), 80);
    for (auto key : {kAtom_dihedral_atom, kAtom_improper_atom})
    {
        EXPECT_EQ(f.span(key)(1, 0), 17);
        EXPECT_EQ(f.span(key)(1, 1), 80);
        EXPECT_EQ(f.span(key)(1, 2), 91);
    }
    for (auto key : {kAtom_angle_type, kAtom_dihedral_type, kAtom_improper_type})
        EXPECT_EQ(f.span(key)(1, 0), 9);
}

TEST(MolpyExchange, FromMolpyKeepsBondOrderForInterleavedOwners)
{
    using namespace ATV;
    {
        auto fr = tagged_chain();
        column(*fr, "bonds", "atomi", {2, 0, 2});
        column(*fr, "bonds", "atomj", {3, 1, 0});
        column(*fr, "bonds", "type_id", {5, 6, 7});
        const auto f = cpu::from_molpy(*fr);
        ASSERT_EQ(f.span(kAtom_num_bond)[2], 2);
        EXPECT_EQ(f.span(kAtom_bond_atom)(2, 0), 17);
        EXPECT_EQ(f.span(kAtom_bond_type)(2, 0), 5);
        EXPECT_EQ(f.span(kAtom_bond_atom)(2, 1), 80);
        EXPECT_EQ(f.span(kAtom_bond_type)(2, 1), 7);
        ASSERT_EQ(f.span(kAtom_num_bond)[0], 1);
        EXPECT_EQ(f.span(kAtom_bond_atom)(0, 0), 4);
        EXPECT_EQ(f.span(kAtom_bond_type)(0, 0), 6);
    }
    {
        auto fr = tagged_chain();
        column(*fr, "bonds", "atomi", {1, 0, 1});
        column(*fr, "bonds", "atomj", {3, 1, 2});
        column(*fr, "bonds", "type_id", {2, 5, 0});
        const auto f = cpu::from_molpy(*fr);
        ASSERT_TRUE(f.has_bonded());
        ASSERT_EQ(f.meta.get(kBondPerAtom), 2);
        ASSERT_EQ(f.span(kAtom_num_bond)[1], 2);
        EXPECT_EQ(f.span(kAtom_bond_atom)(1, 0), 17);
        EXPECT_EQ(f.span(kAtom_bond_type)(1, 0), 2);
        EXPECT_EQ(f.span(kAtom_bond_atom)(1, 1), 91);
        EXPECT_EQ(f.span(kAtom_bond_type)(1, 1), 0);
        EXPECT_EQ(f.span(kAtom_bond_atom)(0, 0), 4);
        EXPECT_EQ(f.span(kAtom_bond_type)(0, 0), 5);
    }
    {
        auto fr = tagged_chain();
        column(*fr, "bonds", "atomi", {2, 0, 2});
        column(*fr, "bonds", "atomj", {3, 1, 0});
        column(*fr, "bonds", "type_id", {7, 5, 6});
        const auto f = cpu::from_molpy(*fr);
        ASSERT_EQ(f.span(kAtom_num_bond)[2], 2);
        EXPECT_EQ(f.span(kAtom_bond_atom)(2, 0), 17);
        EXPECT_EQ(f.span(kAtom_bond_atom)(2, 1), 80);
        EXPECT_EQ(f.span(kAtom_bond_type)(2, 0), 7);
        EXPECT_EQ(f.span(kAtom_bond_type)(2, 1), 6);
        ASSERT_EQ(f.span(kAtom_num_bond)[0], 1);
        EXPECT_EQ(f.span(kAtom_bond_atom)(0, 0), 4);
        EXPECT_EQ(f.span(kAtom_bond_type)(0, 0), 5);
    }
    {
        auto fr = tagged_chain();
        column(*fr, "bonds", "atomi", {2, 0, 2, 2});
        column(*fr, "bonds", "atomj", {3, 1, 0, 1});
        column(*fr, "bonds", "type_id", {5, 6, 7, 0});
        const auto f = cpu::from_molpy(*fr);
        ASSERT_TRUE(f.has_bonded());
        ASSERT_EQ(f.meta.get(kBondPerAtom), 3);
        ASSERT_EQ(f.span(kAtom_num_bond)[2], 3);
        ASSERT_EQ(f.span(kAtom_num_bond)[0], 1);
        EXPECT_EQ(f.span(kAtom_bond_atom)(0, 0), 4);
        EXPECT_EQ(f.span(kAtom_bond_type)(0, 0), 6);
        const std::array<TagInt, 3> partners{17, 80, 4};
        const std::array<int, 3> types{5, 7, 0};
        for (int i = 0; i < 3; ++i)
        {
            EXPECT_EQ(f.span(kAtom_bond_atom)(2, i), partners[i]);
            EXPECT_EQ(f.span(kAtom_bond_type)(2, i), types[i]);
        }
        EXPECT_EQ(f.span(kAtom_nspecial)(2, 0), 3);
        EXPECT_EQ(f.span(kAtom_nspecial)(3, 1), 3);
    }
}

TEST(MolpyExchange, FromMolpyRejectsInvalidTopology)
{
    using namespace ATV;
    for (const auto* block : {"bonds", "angles", "dihedrals", "impropers"})
    {
        SCOPED_TRACE(block);
        const int arity = std::string_view(block) == "bonds" ? 2 : std::string_view(block) == "angles" ? 3 : 4;
        const char* keys[]{"atomi", "atomj", "atomk", "atoml"};
        for (int missing = 0; missing < arity; ++missing)
        {
            auto fr = tagged_chain();
            for (int k = 0; k < arity; ++k)
                column(*fr, block, keys[k], {k == missing ? (1ULL << 32) : static_cast<std::uint64_t>(k)});
            column(*fr, block, "type_id", {1});
            EXPECT_THROW(cpu::from_molpy(*fr), std::runtime_error);
        }
    }
    auto fr = tagged_chain();
    column(*fr, "bonds", "atomi", {0});
    column(*fr, "bonds", "atomj", {4});
    column(*fr, "bonds", "type_id", {1});
    EXPECT_THROW(cpu::from_molpy(*fr), std::runtime_error);
    column(*fr, "bonds", "atomj", {1});
    column(*fr, "bonds", "type_id", {1ULL << 32});
    EXPECT_THROW(cpu::from_molpy(*fr), std::runtime_error);
    auto dup = tagged_chain();
    const std::int32_t tags[]{80, 4, 91, 4};
    molrs::frame_set_column_i32(*dup, "atoms", "tag", {tags, 4});
    EXPECT_THROW(cpu::from_molpy(*dup), std::runtime_error);
}

/// @brief Two hydrogen atoms in a 20 Å cubic box; `declared` adds the
///        `units_style = electronic` annotation.
::rust::Box<molrs::FrameRef> make_h2_molpy(bool declared = true)
{
    auto fr = molrs::frame_new();
    if (declared)
    {
        molrs::KeyedMetaValue units{};
        units.key = "units_style";
        units.dtype = molrs::MetaType::String;
        units.string_value = "electronic";
        molrs::frame_set_meta(*fr, std::move(units));
    }
    const std::vector<double> x = {0.0, 0.74};
    const std::vector<double> y = {0.0, 0.0};
    const std::vector<double> z = {0.0, 0.0};
    const std::vector<std::uint64_t> znum = {1, 1};
    const std::vector<double> mass = {1.008, 1.008};
    const std::vector<std::int32_t> tag = {1, 2};
    molrs::frame_set_column_f64(*fr, "atoms", "x", ::rust::Slice<const double>(x.data(), x.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "y", ::rust::Slice<const double>(y.data(), y.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "z", ::rust::Slice<const double>(z.data(), z.size()));
    molrs::frame_set_column_u64(*fr, "atoms", "atomic_number",
                                ::rust::Slice<const std::uint64_t>(znum.data(), znum.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "mass", ::rust::Slice<const double>(mass.data(), mass.size()));
    molrs::frame_set_column_i32(*fr, "atoms", "tag", ::rust::Slice<const std::int32_t>(tag.data(), tag.size()));
    const std::vector<double> h = {20, 0, 0, 0, 20, 0, 0, 0, 20};
    molrs::frame_set_box(*fr, ::rust::Slice<const double>(h.data(), h.size()),
                         ::rust::Slice<const double>(std::array<double, 3>{0.0, 0.0, 0.0}.data(), 3),
                         ::rust::Slice<const bool>(std::array<bool, 3>{true, true, true}.data(), 3));
    return fr;
}

// Build a fully-populated molpy.Frame with three atoms, one bond, one
// angle, one dihedral, and a cubic box.
::rust::Box<molrs::FrameRef> make_full_frame()
{
    auto fr = molrs::frame_new();
    molrs::KeyedMetaValue unit_meta{};
    unit_meta.key = "units_style";
    unit_meta.dtype = molrs::MetaType::String;
    unit_meta.string_value = "lj";
    molrs::frame_set_meta(*fr, std::move(unit_meta));

    const std::vector<double> x = {0.0, 1.5, 3.0};
    const std::vector<double> y = {0.1, 1.6, 3.1};
    const std::vector<double> z = {0.2, 1.7, 3.2};
    const std::vector<double> vx = {0.01, 0.02, 0.03};
    const std::vector<double> vy = {-0.01, -0.02, -0.03};
    const std::vector<double> vz = {0.04, 0.05, 0.06};
    const std::vector<double> fx = {1.0, 2.0, 3.0};
    const std::vector<double> fy = {-1.0, -2.0, -3.0};
    const std::vector<double> fz = {0.5, 0.6, 0.7};
    const std::vector<double> mass = {12.011, 1.008, 15.999};
    const std::vector<double> charge = {-0.5, 0.25, 0.25};
    const std::vector<std::int32_t> type = {1, 2, 3};
    const std::vector<std::int32_t> tag = {10, 11, 12};

    molrs::frame_set_column_f64(*fr, "atoms", "x", ::rust::Slice<const double>(x.data(), x.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "y", ::rust::Slice<const double>(y.data(), y.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "z", ::rust::Slice<const double>(z.data(), z.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "vx", ::rust::Slice<const double>(vx.data(), vx.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "vy", ::rust::Slice<const double>(vy.data(), vy.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "vz", ::rust::Slice<const double>(vz.data(), vz.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "fx", ::rust::Slice<const double>(fx.data(), fx.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "fy", ::rust::Slice<const double>(fy.data(), fy.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "fz", ::rust::Slice<const double>(fz.data(), fz.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "mass", ::rust::Slice<const double>(mass.data(), mass.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "charge", ::rust::Slice<const double>(charge.data(), charge.size()));
    const std::vector<std::uint64_t> z_num(type.begin(), type.end());
    molrs::frame_set_column_u64(*fr, "atoms", "atomic_number",
                                ::rust::Slice<const std::uint64_t>(z_num.data(), z_num.size()));
    molrs::frame_set_column_i32(*fr, "atoms", "tag", ::rust::Slice<const std::int32_t>(tag.data(), tag.size()));

    // molpy endpoints are zero-based rows into atoms, whose tags are 10, 11, 12.
    const std::vector<std::uint64_t> bi = {0};
    const std::vector<std::uint64_t> bj = {1};
    const std::vector<std::uint64_t> bt = {1};
    molrs::frame_set_column_u64(*fr, "bonds", "atomi", ::rust::Slice<const std::uint64_t>(bi.data(), bi.size()));
    molrs::frame_set_column_u64(*fr, "bonds", "atomj", ::rust::Slice<const std::uint64_t>(bj.data(), bj.size()));
    molrs::frame_set_column_u64(*fr, "bonds", "type_id", ::rust::Slice<const std::uint64_t>(bt.data(), bt.size()));

    const std::vector<std::uint64_t> ai = {0};
    const std::vector<std::uint64_t> aj = {1};
    const std::vector<std::uint64_t> ak = {2};
    const std::vector<std::uint64_t> at = {1};
    molrs::frame_set_column_u64(*fr, "angles", "atomi", ::rust::Slice<const std::uint64_t>(ai.data(), ai.size()));
    molrs::frame_set_column_u64(*fr, "angles", "atomj", ::rust::Slice<const std::uint64_t>(aj.data(), aj.size()));
    molrs::frame_set_column_u64(*fr, "angles", "atomk", ::rust::Slice<const std::uint64_t>(ak.data(), ak.size()));
    molrs::frame_set_column_u64(*fr, "angles", "type_id", ::rust::Slice<const std::uint64_t>(at.data(), at.size()));

    const std::vector<std::uint64_t> di = {0};
    const std::vector<std::uint64_t> dj = {1};
    const std::vector<std::uint64_t> dk = {2};
    const std::vector<std::uint64_t> dl = {2};
    const std::vector<std::uint64_t> dt = {1};
    molrs::frame_set_column_u64(*fr, "dihedrals", "atomi", ::rust::Slice<const std::uint64_t>(di.data(), di.size()));
    molrs::frame_set_column_u64(*fr, "dihedrals", "atomj", ::rust::Slice<const std::uint64_t>(dj.data(), dj.size()));
    molrs::frame_set_column_u64(*fr, "dihedrals", "atomk", ::rust::Slice<const std::uint64_t>(dk.data(), dk.size()));
    molrs::frame_set_column_u64(*fr, "dihedrals", "atoml", ::rust::Slice<const std::uint64_t>(dl.data(), dl.size()));
    molrs::frame_set_column_u64(*fr, "dihedrals", "type_id", ::rust::Slice<const std::uint64_t>(dt.data(), dt.size()));

    // Cubic box, row-major 3x3 H.
    const std::vector<double> h = {20.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0};
    molrs::frame_set_box(*fr, ::rust::Slice<const double>(h.data(), h.size()),
                         ::rust::Slice<const double>(std::array<double, 3>{0.0, 0.0, 0.0}.data(), 3),
                         ::rust::Slice<const bool>(std::array<bool, 3>{true, true, true}.data(), 3));

    return fr;
}

// Extend the fully-populated frame with per-axis PBC image columns
// (i32 in molpy, ImageInt = int32 [n,3] in cpu::Frame) for the to_molpy
// contract tests. Values beyond the int8 range (|image| > 127) prove the
// round trip is exact, not a narrowing.

::rust::Box<molrs::FrameRef> make_contract_frame()
{
    auto fr = make_full_frame();

    const std::vector<std::int32_t> ix = {1, -1, 200000};
    const std::vector<std::int32_t> iy = {0, 3, -2};
    const std::vector<std::int32_t> iz = {-1, 0, 4};
    molrs::frame_set_column_i32(*fr, "atoms", "ix", ::rust::Slice<const std::int32_t>(ix.data(), ix.size()));
    molrs::frame_set_column_i32(*fr, "atoms", "iy", ::rust::Slice<const std::int32_t>(iy.data(), iy.size()));
    molrs::frame_set_column_i32(*fr, "atoms", "iz", ::rust::Slice<const std::int32_t>(iz.data(), iz.size()));

    return fr;
}

// Minimal molpy frame: required columns only (x/y/z/type), no box, no
// topology, no tag/image columns.
::rust::Box<molrs::FrameRef> make_minimal_frame()
{
    auto fr = molrs::frame_new();
    molrs::KeyedMetaValue unit_meta{};
    unit_meta.key = "units_style";
    unit_meta.dtype = molrs::MetaType::String;
    unit_meta.string_value = "lj";
    molrs::frame_set_meta(*fr, std::move(unit_meta));
    const std::vector<double> x = {0.0, 1.0};
    const std::vector<std::int32_t> type = {1, 1};
    molrs::frame_set_column_f64(*fr, "atoms", "x", ::rust::Slice<const double>(x.data(), x.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "y", ::rust::Slice<const double>(x.data(), x.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "z", ::rust::Slice<const double>(x.data(), x.size()));
    const std::vector<std::uint64_t> z_num(type.begin(), type.end());
    molrs::frame_set_column_u64(*fr, "atoms", "atomic_number",
                                ::rust::Slice<const std::uint64_t>(z_num.data(), z_num.size()));
    return fr;
}

/// @brief A molpy frame with three atoms' positions and nothing else.
::rust::Box<molrs::FrameRef> positions_only_frame()
{
    auto fr = molrs::frame_new();
    molrs::KeyedMetaValue unit_meta{};
    unit_meta.key = "units_style";
    unit_meta.dtype = molrs::MetaType::String;
    unit_meta.string_value = "lj";
    molrs::frame_set_meta(*fr, std::move(unit_meta));
    const std::vector<double> x = {0.0, 1.0, 2.0};
    molrs::frame_set_column_f64(*fr, "atoms", "x", ::rust::Slice<const double>(x.data(), x.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "y", ::rust::Slice<const double>(x.data(), x.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "z", ::rust::Slice<const double>(x.data(), x.size()));
    return fr;
}

} // namespace

TEST(MolpyExchange, MaterializeAllowsOnlyExplicitEmptyCoordinatesForSnapshots)
{
    auto fr = molrs::frame_new();
    molrs::KeyedMetaValue units{};
    units.key = "units_style";
    units.dtype = molrs::MetaType::String;
    units.string_value = "lj";
    molrs::frame_set_meta(*fr, std::move(units));
    const std::vector<double> empty;
    const ::rust::Slice<const double> column(empty.data(), empty.size());
    molrs::frame_set_column_f64(*fr, "atoms", "x", column);
    molrs::frame_set_column_f64(*fr, "atoms", "y", column);
    constexpr auto allow = ATV::cpu::internal::EmptyHost::allow;
    EXPECT_THROW(ATV::cpu::internal::materialize(*fr, allow), std::runtime_error);
    molrs::frame_set_column_f64(*fr, "atoms", "z", column);
    EXPECT_THROW(ATV::cpu::from_molpy(*fr), std::runtime_error);
    EXPECT_EQ(ATV::cpu::internal::materialize(*fr, allow).nlocal(), 0);
}

TEST(MolpyExchange, FromMolpyReadsPositionsAndAtomCount)
{
    auto fr = make_h2_molpy();
    ATV::cpu::Frame frame = ATV::cpu::from_molpy(*fr);
    EXPECT_EQ(frame.nlocal(), 2);
    EXPECT_NEAR(frame.span(ATV::kAtom_x)[0], 0.0, 1e-12);
    EXPECT_NEAR(frame.span(ATV::kAtom_x)[1], 0.74, 1e-12);
}

TEST(MolpyExchange, FromMolpyRejectsMissingAtomsBlock)
{
    auto fr = molrs::frame_new();
    molrs::KeyedMetaValue units{};
    units.key = "units_style";
    units.dtype = molrs::MetaType::String;
    units.string_value = "electronic";
    molrs::frame_set_meta(*fr, std::move(units));
    EXPECT_THROW(ATV::cpu::from_molpy(*fr), std::runtime_error);
}

TEST(MolpyExchange, FromMolpyRejectsMissingPositionsNamingTheField)
{
    auto fr = molrs::frame_new();
    molrs::KeyedMetaValue unit_meta{};
    unit_meta.key = "units_style";
    unit_meta.dtype = molrs::MetaType::String;
    unit_meta.string_value = "lj";
    molrs::frame_set_meta(*fr, std::move(unit_meta));
    // type present, x/y/z absent.
    const std::vector<std::int32_t> type = {1, 2};
    const std::vector<std::uint64_t> z_num(type.begin(), type.end());
    molrs::frame_set_column_u64(*fr, "atoms", "atomic_number",
                                ::rust::Slice<const std::uint64_t>(z_num.data(), z_num.size()));

    try
    {
        Frame cf = from_molpy(*fr);
        FAIL() << "materialize must throw when atoms.x is absent";
    }
    catch (const std::exception& e)
    {
        EXPECT_NE(std::string(e.what()).find('x'), std::string::npos)
            << "exception message must name the missing field: " << e.what();
    }
}

TEST(MolpyExchange, FromMolpyZeroFillsMissingOptionalFields)
{
    auto fr = molrs::frame_new();
    molrs::KeyedMetaValue unit_meta{};
    unit_meta.key = "units_style";
    unit_meta.dtype = molrs::MetaType::String;
    unit_meta.string_value = "lj";
    molrs::frame_set_meta(*fr, std::move(unit_meta));
    // Only required fields: x, y, z, type. No velocities, no charge.
    const std::vector<double> x = {0.0, 1.0, 2.0};
    const std::vector<std::int32_t> type = {1, 1, 1};
    molrs::frame_set_column_f64(*fr, "atoms", "x", ::rust::Slice<const double>(x.data(), x.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "y", ::rust::Slice<const double>(x.data(), x.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "z", ::rust::Slice<const double>(x.data(), x.size()));
    const std::vector<std::uint64_t> z_num(type.begin(), type.end());
    molrs::frame_set_column_u64(*fr, "atoms", "atomic_number",
                                ::rust::Slice<const std::uint64_t>(z_num.data(), z_num.size()));

    Frame cf = from_molpy(*fr); // must NOT throw

    ASSERT_EQ(cf.nlocal(), 3);
    for (int i = 0; i < 3; ++i)
    {
        EXPECT_DOUBLE_EQ(cf.span(ATV::kAtom_vx)[i], 0.0);
        EXPECT_DOUBLE_EQ(cf.span(ATV::kAtom_vy)[i], 0.0);
        EXPECT_DOUBLE_EQ(cf.span(ATV::kAtom_vz)[i], 0.0);
        EXPECT_DOUBLE_EQ(cf.span(ATV::kAtom_fx)[i], 0.0);
        EXPECT_DOUBLE_EQ(cf.span(ATV::kAtom_charge)[i], 0.0);
    }
    // No topology -> per-atom counts all zero.
    for (int i = 0; i < cf.nlocal(); ++i)
    {
        EXPECT_EQ(cf.span(ATV::kAtom_num_bond)[i], 0);
        EXPECT_EQ(cf.span(ATV::kAtom_num_angle)[i], 0);
        EXPECT_EQ(cf.span(ATV::kAtom_num_dihedral)[i], 0);
    }
}

TEST(MolpyExchange, FromMolpyScattersTopologyByTagAndReadsBox)
{
    auto fr = make_full_frame();

    Frame cf = from_molpy(*fr);

    ASSERT_EQ(cf.nlocal(), 3);
    int n_bond = 0;
    int n_angle = 0;
    int n_dihedral = 0;
    for (int i = 0; i < cf.nlocal(); ++i)
    {
        n_bond += cf.span(ATV::kAtom_num_bond)[i];
        n_angle += cf.span(ATV::kAtom_num_angle)[i];
        n_dihedral += cf.span(ATV::kAtom_num_dihedral)[i];
    }
    ASSERT_EQ(n_bond, 1);
    ASSERT_EQ(n_angle, 1);
    ASSERT_EQ(n_dihedral, 1);

    // cpu side: topology scattered into the per-atom layout, keyed by tag.
    // bond (tags 10-11): first endpoint 10 -> row 0 owns; partner tag 11.
    ASSERT_EQ(cf.span(ATV::kAtom_num_bond)[0], 1);
    EXPECT_EQ(cf.span(ATV::kAtom_bond_atom)(0, 0), 11);
    EXPECT_EQ(cf.span(ATV::kAtom_bond_type)(0, 0), 1);
    // angle (10-11-12): center tag 11 -> row 1 owns; k-partner tag is 12.
    ASSERT_EQ(cf.span(ATV::kAtom_num_angle)[1], 1);
    EXPECT_EQ(cf.span(ATV::kAtom_angle_atom)(1, 1), 12);
    // dihedral (10-11-12-12): atom-j tag 11 -> row 1 owns; l-partner tag 12.
    ASSERT_EQ(cf.span(ATV::kAtom_num_dihedral)[1], 1);
    EXPECT_EQ(cf.span(ATV::kAtom_dihedral_atom)(1, 2), 12);

    EXPECT_DOUBLE_EQ(cf.box.length(0), 20.0);
    EXPECT_DOUBLE_EQ(cf.box.length(1), 20.0);
    EXPECT_DOUBLE_EQ(cf.box.length(2), 20.0);
}

// Neither identity column is required at the boundary: an absent one is left
// OUT of the Frame (not zero-filled), and reading it throws the how-to.
TEST(MolpyExchange, FromMolpyLeavesOutAbsentIdentityColumns)
{
    auto fr = positions_only_frame();
    Frame cf = from_molpy(*fr);
    ASSERT_EQ(cf.nlocal(), 3);
    EXPECT_FALSE(cf.has("atoms", "pw_species"));
    EXPECT_FALSE(cf.has("atoms", "type"));
    EXPECT_FALSE(cf.has("atoms", "atomic_number"));
    try
    {
        (void)cf.span(ATV::kAtom_type);
        FAIL() << "reading an absent type column must throw";
    }
    catch (const std::exception& e)
    {
        EXPECT_NE(std::string(e.what()).find("type_id"), std::string::npos)
            << "the how-to must name molpy atoms.type_id: " << e.what();
    }
    try
    {
        (void)cf.span(ATV::kAtom_atomic_number);
        FAIL() << "reading an absent species column must throw";
    }
    catch (const std::exception& e)
    {
        EXPECT_NE(std::string(e.what()).find("fill_atomic_numbers"), std::string::npos)
            << "the how-to must name the explicit converter: " << e.what();
    }
}

// `type_id` and `atomic_number` land in two columns, one meaning each.
TEST(MolpyExchange, FromMolpyReadsTypeIdAndAtomicNumberIntoOwnColumns)
{
    auto fr = positions_only_frame();
    const std::vector<std::uint64_t> type_id = {1, 2, 2};
    const std::vector<std::uint64_t> z_num = {0, 8, 1};
    molrs::frame_set_column_u64(*fr, "atoms", "type_id",
                                ::rust::Slice<const std::uint64_t>(type_id.data(), type_id.size()));
    molrs::frame_set_column_u64(*fr, "atoms", "atomic_number",
                                ::rust::Slice<const std::uint64_t>(z_num.data(), z_num.size()));
    Frame cf = from_molpy(*fr);
    for (int i = 0; i < 3; ++i)
    {
        EXPECT_EQ(cf.span(ATV::kAtom_type)[i], static_cast<int>(type_id[i]));
        EXPECT_EQ(cf.span(ATV::kAtom_atomic_number)[i], static_cast<int>(z_num[i]));
    }
}

// A coarse-grained frame: force-field types, no species column at all.
TEST(MolpyExchange, FromMolpyWithTypeIdAloneLeavesNoSpecies)
{
    auto fr = positions_only_frame();
    const std::vector<std::uint64_t> type_id = {3, 1, 2};
    molrs::frame_set_column_u64(*fr, "atoms", "type_id",
                                ::rust::Slice<const std::uint64_t>(type_id.data(), type_id.size()));
    Frame cf = from_molpy(*fr);
    EXPECT_TRUE(cf.has("atoms", "type"));
    EXPECT_FALSE(cf.has("atoms", "atomic_number"));
    EXPECT_EQ(cf.span(ATV::kAtom_type)[0], 3);
}

TEST(MolpyExchange, FromMolpyRejectsAtomicNumberAbove118)
{
    auto fr = positions_only_frame();
    const std::vector<std::uint64_t> z_num = {1, 119, 1};
    molrs::frame_set_column_u64(*fr, "atoms", "atomic_number",
                                ::rust::Slice<const std::uint64_t>(z_num.data(), z_num.size()));
    EXPECT_THROW((void)from_molpy(*fr), std::runtime_error);
}

// Species cross as Z only. A frame spelling symbols alone carries no species
// column, and reading one names the conversion; after the explicit molpy
// conversion (frame_fill_atomic_numbers) it materializes with Z in
// kAtom_atomic_number. Symbols are never read as types either.
TEST(MolpyExchange, FromMolpyReadsSpeciesOnlyFromAtomicNumbers)
{
    auto fr = molrs::frame_new();
    molrs::KeyedMetaValue units{};
    units.key = "units_style";
    units.dtype = molrs::MetaType::String;
    units.string_value = "electronic";
    molrs::frame_set_meta(*fr, std::move(units));
    const std::vector<double> x = {0.0, 0.96};
    const std::vector<double> zero = {0.0, 0.0};
    molrs::frame_set_column_f64(*fr, "atoms", "x", ::rust::Slice<const double>(x.data(), x.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "y", ::rust::Slice<const double>(zero.data(), zero.size()));
    molrs::frame_set_column_f64(*fr, "atoms", "z", ::rust::Slice<const double>(zero.data(), zero.size()));
    const std::vector<::rust::String> symbols = {"O", "H"};
    molrs::frame_set_column_str(*fr, "atoms", "element",
                                ::rust::Slice<const ::rust::String>(symbols.data(), symbols.size()));

    {
        const ATV::cpu::Frame symbols_only = ATV::cpu::from_molpy(*fr);
        EXPECT_FALSE(symbols_only.has("atoms", "atomic_number"));
        EXPECT_FALSE(symbols_only.has("atoms", "type"));
        try
        {
            (void)symbols_only.span(ATV::kAtom_atomic_number);
            FAIL() << "a symbols-only frame must not carry species";
        }
        catch (const std::runtime_error& e)
        {
            EXPECT_NE(std::string(e.what()).find("fill_atomic_numbers"), std::string::npos) << e.what();
        }
    }

    molrs::frame_fill_atomic_numbers(*fr);
    ATV::cpu::Frame frame = ATV::cpu::from_molpy(*fr);
    ASSERT_EQ(frame.nlocal(), 2);
    EXPECT_EQ(frame.span(ATV::kAtom_atomic_number)[0], 8);
    EXPECT_EQ(frame.span(ATV::kAtom_atomic_number)[1], 1);
    EXPECT_FALSE(frame.has("atoms", "type"));
}

TEST(MolpyExchange, FromMolpyCreatesOnlySchemaColumns)
{
    // The reverse direction: materialize builds a frame with the schema
    // columns only — no extension columns are invented from stray molpy
    // columns, and the mapping facade reports exactly that.
    auto fr = make_contract_frame();
    Frame cf = from_molpy(*fr);

    // Every schema column but `type`: the contract frame carries no
    // `type_id`, so the identity column is left out, not invented.
    EXPECT_EQ(static_cast<int>(cf.block("atoms").columns().size()), ATV::kAtomFieldCount - 1);
    EXPECT_FALSE(cf.has("atoms", "type"));
    EXPECT_TRUE(cf.has("atoms", "atomic_number"));
    EXPECT_TRUE(cf.has("atoms", "x"));
    EXPECT_FALSE(cf.has("atoms", "rho"));

    // Bookkeeping meta views are live off the materialized frame.
    EXPECT_EQ(cf.meta.get(ATV::kNLocal), 3);
}

TEST(MolpyExchange, FromMolpyRejectsSyntheticResultBlocks)
{
    for (const char* block : {"scalars", "stress"})
    {
        auto fr = make_minimal_frame();
        const std::vector<double> values = {0.0};
        molrs::frame_set_column_f64(*fr, block, "energy", ::rust::Slice<const double>(values.data(), values.size()));
        EXPECT_THROW(
            {
                try
                {
                    (void)from_molpy(*fr);
                }
                catch (const std::runtime_error& error)
                {
                    EXPECT_NE(std::string(error.what()).find(block), std::string::npos);
                    throw;
                }
            },
            std::runtime_error);
    }
}

TEST(MolpyExchange, FromMolpyRejectsUnknownAtomColumns)
{
    auto fr = make_minimal_frame();
    const std::vector<double> rho = {1.0, 2.0};
    molrs::frame_set_column_f64(*fr, "atoms", "rho", ::rust::Slice<const double>(rho.data(), rho.size()));
    EXPECT_THROW((void)from_molpy(*fr), std::runtime_error);
}

TEST(MolpyExchange, FromMolpyAcceptsGraphAnnotationColumns)
{
    // A molecule molpy parsed and embedded states its formal charges and
    // drawn-hydrogen counts; they are graph annotations, read past.
    auto fr = make_minimal_frame();
    const std::vector<std::uint64_t> h_count = {0, 0};
    molrs::frame_set_column_u64(*fr, "atoms", "h_count",
                                ::rust::Slice<const std::uint64_t>(h_count.data(), h_count.size()));
    EXPECT_NO_THROW((void)from_molpy(*fr));
}

TEST(MolpyExchange, FromMolpyReadsNonSymmetricCellAsColumnLattice)
{
    auto fr = make_h2_molpy();
    const std::vector<double> h = {4, 1.5, 0.2, 0, 5, 0.7, 0, 0, 6};
    molrs::frame_set_box(*fr, ::rust::Slice<const double>(h.data(), h.size()),
                         ::rust::Slice<const double>(std::array<double, 3>{0.0, 0.0, 0.0}.data(), 3),
                         ::rust::Slice<const bool>(std::array<bool, 3>{true, true, true}.data(), 3));
    auto frame = ATV::cpu::from_molpy(*fr);
    const ATV::Vec3 frac{0.2, 0.3, 0.4};
    const auto cart = frame.box.cell() * frac;
    EXPECT_NEAR(cart[0], 1.33, 1e-12);
    EXPECT_NEAR(cart[1], 1.78, 1e-12);
    EXPECT_NEAR(cart[2], 2.4, 1e-12);
}

TEST(MolpyExchange, FromMolpyRejectsBoxOriginAndPartialPeriodicity)
{
    auto frame = make_h2_molpy();
    const std::array<double, 9> cell{20, 0, 0, 0, 20, 0, 0, 0, 20};
    const std::array<double, 3> shifted{1, 0, 0};
    const std::array<double, 3> zero{};
    const std::array<bool, 3> periodic{true, true, true};
    const std::array<bool, 3> slab{true, true, false};
    const auto conversion_error = [&] {
        try
        {
            ATV::cpu::from_molpy(*frame);
        }
        catch (const std::runtime_error& error)
        {
            return std::string(error.what());
        }
        return std::string{};
    };
    molrs::frame_set_box(*frame, {cell.data(), cell.size()}, {shifted.data(), shifted.size()},
                         {periodic.data(), periodic.size()});
    EXPECT_NE(conversion_error().find("nonzero box origin"), std::string::npos);
    molrs::frame_set_box(*frame, {cell.data(), cell.size()}, {zero.data(), zero.size()}, {slab.data(), slab.size()});
    EXPECT_NE(conversion_error().find("periodicity"), std::string::npos);
}

TEST(MolpyExchange, FromMolpyWithTargetProfileRejectsMissingUnits)
{
    auto fr = make_h2_molpy(false);
    EXPECT_THROW(ATV::cpu::from_molpy(*fr, "metal"), std::invalid_argument);
}

TEST(MolpyExchange, FromMolpyForRunRejectsMissingUnits)
{
    auto fr = make_h2_molpy(false);
    EXPECT_THROW(ATV::cpu::from_molpy_for_run(*fr, "metal"), std::invalid_argument);
}

TEST(MolpyExchange, FromMolpyWithTargetProfileRoundTripsInOriginalUnits)
{
    auto fr = make_h2_molpy();
    auto annotated = ATV::cpu::from_molpy(*fr);
    ATV::units::annotate(annotated, "real");
    annotated.span(ATV::kAtom_vx)[0] = .5;
    ATV::cpu::to_molpy(annotated, *fr, false);
    auto work = ATV::cpu::from_molpy(*fr, "metal");
    EXPECT_NEAR(work.span(ATV::kAtom_vx)[0], 500., 1e-10);
    work.span(ATV::kAtom_vx)[0] = 1000.;
    work.meta.get(ATV::kEnergy) = 1.;
    ATV::cpu::to_molpy(work, *fr);
    auto output = ATV::cpu::from_molpy(*fr);
    EXPECT_EQ(ATV::units::frame_profile(output), "real");
    EXPECT_NEAR(output.span(ATV::kAtom_vx)[0], 1., 1e-12);
    EXPECT_NEAR(output.meta.get(ATV::kEnergy), 23.060547830619, 1e-10);
}

TEST(MolpyExchange, ToMolpyWritesAtomStateAndTypedMetadata)
{
    auto fr = make_full_frame();

    Frame cf = from_molpy(*fr);

    ASSERT_EQ(cf.nlocal(), 3);

    // Mutate the cpu::Frame so write-back has something distinct to carry.
    cf.span(ATV::kAtom_x)[1] = 7.25;
    cf.span(ATV::kAtom_vy)[2] = -9.5;
    cf.span(ATV::kAtom_fz)[0] = 42.0;
    cf.span(ATV::kAtom_charge)[0] = -0.875;
    cf.meta.get(ATV::kEnergy) = -123.5;
    cf.meta.get(ATV::kKinetic) = 64.25;
    cf.meta.get(ATV::kConserved) = -59.25;
    for (int k = 0; k < 6; ++k)
    {
        cf.meta.get(ATV::kStress)[k] = 1.0 + k;
        cf.meta.get(ATV::kStressKinetic)[k] = 10.0 + k;
    }

    to_molpy(cf, *fr);

    // The exported columns must outlive the borrowed write-back slices.
    cf.span(ATV::kAtom_x)[1] = 0;
    cf.span(ATV::kAtom_fz)[0] = 0;

    // Read every per-atom column back out of the molpy.Frame.
    auto rx = molrs::frame_column_f64(*fr, "atoms", "x");
    auto ry = molrs::frame_column_f64(*fr, "atoms", "y");
    auto rz = molrs::frame_column_f64(*fr, "atoms", "z");
    auto rvx = molrs::frame_column_f64(*fr, "atoms", "vx");
    auto rvy = molrs::frame_column_f64(*fr, "atoms", "vy");
    auto rvz = molrs::frame_column_f64(*fr, "atoms", "vz");
    auto rfx = molrs::frame_column_f64(*fr, "atoms", "fx");
    auto rfy = molrs::frame_column_f64(*fr, "atoms", "fy");
    auto rfz = molrs::frame_column_f64(*fr, "atoms", "fz");
    auto rq = molrs::frame_column_f64(*fr, "atoms", "charge");

    ASSERT_EQ(rx.size(), 3u);
    for (int i = 0; i < 3; ++i)
    {
        EXPECT_DOUBLE_EQ(rx[i], i == 1 ? 7.25 : cf.span(ATV::kAtom_x)[i]);
        EXPECT_DOUBLE_EQ(ry[i], cf.span(ATV::kAtom_y)[i]);
        EXPECT_DOUBLE_EQ(rz[i], cf.span(ATV::kAtom_z)[i]);
        EXPECT_DOUBLE_EQ(rvx[i], cf.span(ATV::kAtom_vx)[i]);
        EXPECT_DOUBLE_EQ(rvy[i], cf.span(ATV::kAtom_vy)[i]);
        EXPECT_DOUBLE_EQ(rvz[i], cf.span(ATV::kAtom_vz)[i]);
        EXPECT_DOUBLE_EQ(rfx[i], cf.span(ATV::kAtom_fx)[i]);
        EXPECT_DOUBLE_EQ(rfy[i], cf.span(ATV::kAtom_fy)[i]);
        EXPECT_DOUBLE_EQ(rfz[i], i == 0 ? 42.0 : cf.span(ATV::kAtom_fz)[i]);
        EXPECT_DOUBLE_EQ(rq[i], cf.span(ATV::kAtom_charge)[i]);
    }

    // System results cross the boundary only as exact typed metadata. No
    // synthetic result block exists in the molpy schema.
    std::vector<molrs::KeyedMetaValue> meta;
    for (const rust::String& key : molrs::frame_meta_keys(*fr))
        meta.push_back(molrs::frame_get_meta(*fr, {key.data(), key.size()}));
    auto find_meta = [&](const char* key) -> const molrs::KeyedMetaValue* {
        for (const auto& entry : meta)
        {
            if (std::string(entry.key.data(), entry.key.size()) == key)
                return &entry;
        }
        return nullptr;
    };
    const auto* energy = find_meta("energy");
    const auto* kinetic = find_meta("kinetic");
    const auto* conserved = find_meta("conserved");
    ASSERT_NE(energy, nullptr);
    ASSERT_NE(kinetic, nullptr);
    ASSERT_NE(conserved, nullptr);
    EXPECT_EQ(energy->dtype, molrs::MetaType::F64);
    EXPECT_DOUBLE_EQ(energy->f64_value, -123.5);
    EXPECT_DOUBLE_EQ(kinetic->f64_value, 64.25);
    EXPECT_DOUBLE_EQ(conserved->f64_value, -59.25);

    const auto* stress = find_meta("stress");
    const auto* stress_kinetic = find_meta("stress_kinetic");
    ASSERT_NE(stress, nullptr);
    ASSERT_NE(stress_kinetic, nullptr);
    EXPECT_EQ(stress->dtype, molrs::MetaType::F64x6);
    EXPECT_EQ(stress_kinetic->dtype, molrs::MetaType::F64x6);
    ASSERT_EQ(stress->f64_values.size(), 6u);
    ASSERT_EQ(stress_kinetic->f64_values.size(), 6u);
    for (int k = 0; k < 6; ++k)
    {
        EXPECT_DOUBLE_EQ(stress->f64_values[k], 1.0 + k);
        EXPECT_DOUBLE_EQ(stress_kinetic->f64_values[k], 10.0 + k);
    }
    EXPECT_FALSE(molrs::frame_has_block(*fr, "scalars"));
    EXPECT_FALSE(molrs::frame_has_block(*fr, "stress"));
    EXPECT_FALSE(molrs::frame_has_block(*fr, "stress_kinetic"));
}

// Contract fields (x/v/f/charge, image, tag, typed metadata) mutated on the
// cpu::Frame must reach the molpy.Frame through to_molpy. image goes back
// through the same ix/iy/iz i32 columns materialize reads (exact i32 both
// ways); tag presents the permuted values (TagInt -> i32 narrowing).
TEST(MolpyExchange, ToMolpyWritesImageAndTagExactly)
{
    auto fr = make_contract_frame();

    Frame cf = from_molpy(*fr);
    ASSERT_EQ(cf.nlocal(), 3);

    // Anchor the materialize read side of the symmetric format first:
    // ix/iy/iz i32 columns landed in the int32 [n,3] image array.
    ASSERT_EQ(cf.span(ATV::kAtom_image)(0, 0), 1);
    ASSERT_EQ(cf.span(ATV::kAtom_image)(2, 0), 200000);
    ASSERT_EQ(cf.span(ATV::kAtom_image)(1, 1), 3);
    ASSERT_EQ(cf.span(ATV::kAtom_image)(2, 2), 4);
    ASSERT_EQ(cf.span(ATV::kAtom_tag)[0], 10);
    ASSERT_EQ(cf.span(ATV::kAtom_tag)[2], 12);

    // Mutate every contract field so to_molpy has distinct values to carry.
    cf.span(ATV::kAtom_x)[1] = 6.75;
    cf.span(ATV::kAtom_vy)[0] = -3.5;
    cf.span(ATV::kAtom_fz)[2] = 17.0;
    cf.span(ATV::kAtom_charge)[1] = 0.125;
    cf.span(ATV::kAtom_image)(0, 0) = 3;          // ix[0]: 1 -> 3
    cf.span(ATV::kAtom_image)(1, 1) = -7;         // iy[1]: 3 -> -7
    cf.span(ATV::kAtom_image)(2, 2) = -1'000'000; // iz[2]: 4 -> -1e6
    // Permute the tags (reverse): {10, 11, 12} -> {12, 11, 10}.
    cf.span(ATV::kAtom_tag)[0] = 12;
    cf.span(ATV::kAtom_tag)[2] = 10;
    cf.meta.get(ATV::kEnergy) = -77.25;
    cf.meta.get(ATV::kKinetic) = 5.5;

    to_molpy(cf, *fr);

    // Established write set still carries the mutations.
    auto rx = molrs::frame_column_f64(*fr, "atoms", "x");
    auto rvy = molrs::frame_column_f64(*fr, "atoms", "vy");
    auto rfz = molrs::frame_column_f64(*fr, "atoms", "fz");
    auto rq = molrs::frame_column_f64(*fr, "atoms", "charge");
    ASSERT_EQ(rx.size(), 3u);
    EXPECT_DOUBLE_EQ(rx[1], 6.75);
    EXPECT_DOUBLE_EQ(rvy[0], -3.5);
    EXPECT_DOUBLE_EQ(rfz[2], 17.0);
    EXPECT_DOUBLE_EQ(rq[1], 0.125);

    // NEW contract: image writes back through ix/iy/iz (exact i32,
    // symmetric with the materialize read format).
    auto rix = molrs::frame_column_i32(*fr, "atoms", "ix");
    auto riy = molrs::frame_column_i32(*fr, "atoms", "iy");
    auto riz = molrs::frame_column_i32(*fr, "atoms", "iz");
    ASSERT_EQ(rix.size(), 3u);
    ASSERT_EQ(riy.size(), 3u);
    ASSERT_EQ(riz.size(), 3u);
    EXPECT_EQ(rix[0], 3) << "mutated image(0,0) must reach molpy atoms.ix";
    EXPECT_EQ(rix[1], -1);
    EXPECT_EQ(rix[2], 200000);
    EXPECT_EQ(riy[0], 0);
    EXPECT_EQ(riy[1], -7) << "mutated image(1,1) must reach molpy atoms.iy";
    EXPECT_EQ(riy[2], -2);
    EXPECT_EQ(riz[0], -1);
    EXPECT_EQ(riz[1], 0);
    EXPECT_EQ(riz[2], -1'000'000) << "mutated image(2,2) must reach molpy atoms.iz";

    // NEW contract: tag writes back (TagInt -> i32 checked narrowing) and
    // presents the permutation.
    auto rtag = molrs::frame_column_i32(*fr, "atoms", "tag");
    ASSERT_EQ(rtag.size(), 3u);
    EXPECT_EQ(rtag[0], 12) << "permuted tag must reach molpy atoms.tag";
    EXPECT_EQ(rtag[1], 11);
    EXPECT_EQ(rtag[2], 10) << "permuted tag must reach molpy atoms.tag";

    // System results stay a typed-metadata write channel. The exchange schema forbids synthetic scalar
    // blocks.
    std::vector<molrs::KeyedMetaValue> meta;
    for (const rust::String& key : molrs::frame_meta_keys(*fr))
        meta.push_back(molrs::frame_get_meta(*fr, {key.data(), key.size()}));
    auto find_meta = [&](const char* key) -> const molrs::KeyedMetaValue* {
        for (const auto& entry : meta)
        {
            if (std::string(entry.key.data(), entry.key.size()) == key)
                return &entry;
        }
        return nullptr;
    };
    const auto* energy = find_meta("energy");
    const auto* kinetic = find_meta("kinetic");
    ASSERT_NE(energy, nullptr);
    ASSERT_NE(kinetic, nullptr);
    EXPECT_EQ(energy->dtype, molrs::MetaType::F64);
    EXPECT_EQ(kinetic->dtype, molrs::MetaType::F64);
    EXPECT_DOUBLE_EQ(energy->f64_value, -77.25);
    EXPECT_DOUBLE_EQ(kinetic->f64_value, 5.5);
    EXPECT_FALSE(molrs::frame_has_block(*fr, "scalars"));
}

// Non-contract fields (type / mass / topology blocks) are static run inputs
// and designated non-write-back: mutating them on the cpu::Frame must NOT
// leak into the molpy.Frame — every such column keeps its pre-materialize
// value. The box is NOT in this set (see the box write-back tests below).
TEST(MolpyExchange, ToMolpyLeavesNonContractFieldsUntouched)
{
    auto fr = make_contract_frame();

    Frame cf = from_molpy(*fr);
    ASSERT_EQ(cf.nlocal(), 3);

    // Mutate NON-contract fields...
    cf.span(ATV::kAtom_atomic_number)[0] = 99;
    cf.span(ATV::kAtom_mass)[1] = 999.9;
    // ...plus one contract sentinel proving to_molpy actually ran.
    cf.span(ATV::kAtom_x)[0] = 8.5;

    to_molpy(cf, *fr);

    auto rx = molrs::frame_column_f64(*fr, "atoms", "x");
    ASSERT_EQ(rx.size(), 3u);
    ASSERT_DOUBLE_EQ(rx[0], 8.5) << "sentinel: to_molpy must have run";

    // type / mass keep the make_full_frame originals.
    auto rtype = molrs::frame_column_u64(*fr, "atoms", "atomic_number");
    ASSERT_EQ(rtype.size(), 3u);
    EXPECT_EQ(rtype[0], 1) << "atoms.atomic_number is non-write-back";
    EXPECT_EQ(rtype[1], 2);
    EXPECT_EQ(rtype[2], 3);
    auto rmass = molrs::frame_column_f64(*fr, "atoms", "mass");
    ASSERT_EQ(rmass.size(), 3u);
    EXPECT_DOUBLE_EQ(rmass[0], 12.011);
    EXPECT_DOUBLE_EQ(rmass[1], 1.008) << "atoms.mass is non-write-back";
    EXPECT_DOUBLE_EQ(rmass[2], 15.999);

    // Topology blocks stay exactly as materialized.
    EXPECT_EQ(static_cast<int>(molrs::frame_block_n_rows(*fr, "bonds")), 1);
    EXPECT_EQ(static_cast<int>(molrs::frame_block_n_rows(*fr, "angles")), 1);
    EXPECT_EQ(static_cast<int>(molrs::frame_block_n_rows(*fr, "dihedrals")), 1);
    auto bi = molrs::frame_column_u64(*fr, "bonds", "atomi");
    auto bj = molrs::frame_column_u64(*fr, "bonds", "atomj");
    auto bt = molrs::frame_column_u64(*fr, "bonds", "type_id");
    ASSERT_EQ(bi.size(), 1u);
    EXPECT_EQ(bi[0], 0);
    EXPECT_EQ(bj[0], 1);
    EXPECT_EQ(bt[0], 1);
    auto ak = molrs::frame_column_u64(*fr, "angles", "atomk");
    ASSERT_EQ(ak.size(), 1u);
    EXPECT_EQ(ak[0], 2);
    auto dl = molrs::frame_column_u64(*fr, "dihedrals", "atoml");
    ASSERT_EQ(dl.size(), 1u);
    EXPECT_EQ(dl[0], 2);
}

// A barostatted cell is an OUTPUT of a run, so a Box
// mutated on the cpu::Frame must reach the molpy.Frame through to_molpy —
// exact doubles, no rescaling, no rounding.
TEST(MolpyExchange, ToMolpyWritesMutatedBox)
{
    auto fr = make_full_frame();

    Frame cf = from_molpy(*fr);
    ASSERT_EQ(cf.nlocal(), 3);
    ASSERT_DOUBLE_EQ(cf.box.length(0), 20.0); // anchor the read side

    // Barostat-shaped mutation: isotropic volume scale h <- 1.1 h.
    cf.box.scale_isotropic(1.1);
    // ...plus a second contract field, to prove the box write does not
    // displace the established per-atom write set.
    cf.span(ATV::kAtom_x)[1] = 6.75;

    to_molpy(cf, *fr);

    const double scaled = 20.0 * 1.1;
    auto h = molrs::frame_box(*fr).h;
    ASSERT_EQ(h.size(), 9u);
    EXPECT_DOUBLE_EQ(h[0], scaled) << "a barostatted cell must reach the molpy box; without this a "
                                      "Python caller can never observe the NPT cell";
    EXPECT_DOUBLE_EQ(h[4], scaled);
    EXPECT_DOUBLE_EQ(h[8], scaled);
    EXPECT_DOUBLE_EQ(h[1], 0.0);
    EXPECT_DOUBLE_EQ(h[2], 0.0);
    EXPECT_DOUBLE_EQ(h[3], 0.0);
    EXPECT_DOUBLE_EQ(h[5], 0.0);
    EXPECT_DOUBLE_EQ(h[6], 0.0);
    EXPECT_DOUBLE_EQ(h[7], 0.0);

    // Positions still round-trip through the same call.
    auto rx = molrs::frame_column_f64(*fr, "atoms", "x");
    ASSERT_EQ(rx.size(), 3u);
    EXPECT_DOUBLE_EQ(rx[0], cf.span(ATV::kAtom_x)[0]);
    EXPECT_DOUBLE_EQ(rx[1], 6.75);
    EXPECT_DOUBLE_EQ(rx[2], cf.span(ATV::kAtom_x)[2]);

    // to_molpy is a read-only export: the engine-side Box is unchanged.
    EXPECT_DOUBLE_EQ(cf.box.length(0), scaled);
    EXPECT_DOUBLE_EQ(cf.box.cell()(0, 1), 0.0);
}

// The same write-back for a triclinic cell: all nine entries cross, in
// molpy' row-major H order (the cell below is deliberately asymmetric, so a
// transposed write cannot pass).
TEST(MolpyExchange, ToMolpyWritesTriclinicBoxRowMajor)
{
    auto fr = make_full_frame();

    Frame cf = from_molpy(*fr);
    ASSERT_EQ(cf.nlocal(), 3);
    ASSERT_TRUE(cf.box.is_orthorhombic());

    ATV::Mat3 cell;
    cell(0, 0) = 12.0;
    cell(0, 1) = 0.0;
    cell(0, 2) = 0.0;
    cell(1, 0) = 3.5;
    cell(1, 1) = 11.0;
    cell(1, 2) = 0.0;
    cell(2, 0) = -1.25;
    cell(2, 1) = 2.75;
    cell(2, 2) = 13.5;
    cf.box.set_cell(cell);
    ASSERT_FALSE(cf.box.is_orthorhombic());

    to_molpy(cf, *fr);

    auto h = molrs::frame_box(*fr).h;
    ASSERT_EQ(h.size(), 9u);
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            EXPECT_DOUBLE_EQ(h[i * 3 + j], static_cast<double>(cf.box.cell()(i, j)))
                << "triclinic H(" << i << "," << j << ") must cross to molpy row-major";
        }
    }

    // Symmetric with the read side: materializing the written frame gives
    // back the same cell.
    Frame back = from_molpy(*fr);
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
            EXPECT_DOUBLE_EQ(static_cast<double>(back.box.cell()(i, j)), static_cast<double>(cf.box.cell()(i, j)));
    }
}

// Boundary: a minimal frame (required columns only, no box / topology /
// tag / image columns) survives to_molpy without throwing. Note for the box
// write-back: this frame's Box is default-constructed (cell = 0, singular),
// and molpy' frame_set_box rejects a singular cell — so the write-back must
// skip a degenerate cell rather than push it across.
TEST(MolpyExchange, ToMolpySkipsSingularBoxOfMinimalFrame)
{
    auto fr = make_minimal_frame();
    Frame cf = from_molpy(*fr);
    ASSERT_EQ(cf.nlocal(), 2);

    EXPECT_NO_THROW(to_molpy(cf, *fr));
}

TEST(MolpyExchange, ToMolpyWritesOnlySuppliedOrComputedColumns)
{
    const std::vector<const char*> optional = {"vx", "vy", "vz", "fx", "fy", "fz", "charge", "ix", "iy", "iz", "tag"};
    auto fr = make_minimal_frame();
    const auto present = [&] {
        std::set<std::string> found;
        for (const auto& name : molrs::frame_block_columns(*fr, "atoms"))
        {
            for (const char* key : optional)
            {
                if (std::string(name) == key)
                    found.insert(key);
            }
        }
        return found;
    };
    Frame cf = from_molpy(*fr);
    to_molpy(cf, *fr);
    EXPECT_TRUE(present().empty());

    for (const auto& key : {ATV::kAtom_fx, ATV::kAtom_fy, ATV::kAtom_fz})
        cf.span(key)[1] = 2;
    to_molpy(cf, *fr);
    EXPECT_EQ(present(), (std::set<std::string>{"fx", "fy", "fz"}));

    cf = from_molpy(*fr);
    cf.span(ATV::kAtom_image)(0, 1) = 3;
    to_molpy(cf, *fr);
    EXPECT_EQ(present(), (std::set<std::string>{"fx", "fy", "fz", "ix", "iy", "iz"}));
    EXPECT_EQ(std::as_const(cf).span(ATV::kAtom_fx)[1], 2);
}

// A tag that does not fit i32 must fail loud (std::runtime_error naming the
// field), never narrow silently. Only a 64-bit TagInt (-DATV_ID_SIZE=bigbig)
// can hold such a tag, so the test exists only in that build.
#ifdef ATV_ID_BIGBIG
TEST(MolpyExchange, ToMolpyRejectsTagOverflow)
{

    auto fr = make_minimal_frame();
    Frame cf = from_molpy(*fr);
    ASSERT_EQ(cf.nlocal(), 2);

    const std::int64_t over = std::int64_t{std::numeric_limits<std::int32_t>::max()} + 1;
    cf.span(ATV::kAtom_tag)[0] = static_cast<ATV::TagInt>(over);

    try
    {
        to_molpy(cf, *fr);
        FAIL() << "to_molpy must throw std::runtime_error when a tag "
                  "exceeds INT32_MAX instead of silently truncating";
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_NE(std::string(e.what()).find("tag"), std::string::npos)
            << "exception message must name the tag field: " << e.what();
    }
}
#endif // ATV_ID_BIGBIG

TEST(MolpyExchange, ToMolpyKeepsExtensionColumnsLocalAndWritesTypedMeta)
{
    auto fr = make_contract_frame();
    Frame cf = from_molpy(*fr);
    ASSERT_EQ(cf.nlocal(), 3);

    // Attach an extension column and an owned meta entry, then write back.
    const ATV::ColKey<ATV::StorageReal> rho_key{"atoms", "rho", ATV::kDynamicFieldId, ATV::ColDType::Storage};
    cf.block("atoms").insert("rho", ATV::cpu::ColumnSpec{ATV::ColDType::Storage, 1, ATV::ColGroup::Core, 0,
                                                         ATV::kColNone, ATV::kDynamicFieldId});
    auto rho = cf.span(rho_key);
    rho[0] = 1.5;
    rho[1] = 2.5;
    rho[2] = 3.5;
    constexpr ATV::MetaKey<std::string> annealing_stage{"annealing_stage", true};
    cf.meta.insert(annealing_stage, std::string("quench"));

    // A contract field still carries across — the extras do not disturb it.
    cf.span(ATV::kAtom_x)[1] = 6.75;
    to_molpy(cf, *fr);

    auto rx = molrs::frame_column_f64(*fr, "atoms", "x");
    ASSERT_EQ(static_cast<int>(rx.size()), 3);
    EXPECT_DOUBLE_EQ(rx[1], 6.75);

    // The extension column is NOT exported: molpy has no "rho" column.
    for (const auto& column : molrs::frame_block_columns(*fr, "atoms"))
    {
        EXPECT_NE(std::string(column.data(), column.size()), "rho")
            << "an extension column leaked across the FFI boundary";
    }

    // …and it is still intact on the engine side (to_molpy is a read-only
    // export; it must not disturb the frame).
    auto rho_after = cf.span(rho_key);
    EXPECT_EQ(rho_after[1], ATV::StorageReal(2.5));
    EXPECT_EQ(cf.meta.get(annealing_stage), "quench");

    const auto entry = molrs::frame_get_meta(*fr, "annealing_stage");
    EXPECT_EQ(entry.dtype, molrs::MetaType::String);
    EXPECT_EQ(std::string(entry.string_value.data(), entry.string_value.size()), "quench");
}

TEST(MolpyExchange, ToMolpyWritesUnitAnnotationAsTypedMeta)
{
    auto fr = make_h2_molpy();
    auto frame = ATV::cpu::from_molpy(*fr);
    ATV::units::annotate(frame, "real");
    ATV::cpu::to_molpy(frame, *fr, false);
    auto restored = ATV::cpu::from_molpy(*fr);
    EXPECT_EQ(ATV::units::frame_style(restored), ATV::units::Style::real);
}

TEST(MolpyExchange, ToMolpyRejectsLjExportWithoutDestinationReference)
{
    auto fr = make_h2_molpy();
    auto destination = ATV::cpu::from_molpy(*fr);
    ATV::units::annotate(destination, "lj");
    ATV::cpu::to_molpy(destination, *fr, false);
    auto source = destination;
    ATV::units::annotate_reduced_reference(source, {"material", 1.e-26, 1.e-10, 1.e-21});
    EXPECT_THROW(ATV::cpu::to_molpy(source, *fr), std::invalid_argument);
}

TEST(MolpyExchange, FromMolpyPreservesZeroBasedPwSlotsAndRejectsOverflow)
{
    auto fr = positions_only_frame();
    std::vector<std::uint64_t> slots{1, 0, 1};
    for (auto value : {0ULL, 1ULL << 32})
    {
        slots[1] = value;
        molrs::frame_set_column_u64(*fr, "atoms", "pw_species",
                                    ::rust::Slice<const std::uint64_t>(slots.data(), slots.size()));
        if (value)
        {
            EXPECT_THROW(from_molpy(*fr), std::exception);
        }
        else
        {
            const auto frame = from_molpy(*fr);
            EXPECT_EQ(frame.span(ATV::kAtomPwSpecies)[1], 0);
            EXPECT_EQ(frame.span(ATV::kAtomPwSpecies)[2], 1);
        }
    }
}

TEST(MolpyExchange, FromMolpyImportsOptionalBodyIds)
{
    auto fr = positions_only_frame();
    EXPECT_FALSE(from_molpy(*fr).has("atoms", "body_id"));
    const std::array<std::uint64_t, 3> ids{17, 4, 17};
    molrs::frame_set_column_u64(*fr, "atoms", "body_id", ::rust::Slice<const std::uint64_t>(ids.data(), ids.size()));
    const auto frame = from_molpy(*fr);
    EXPECT_EQ(frame.span(ATV::cpu::kAtomBodyId)[1], 4);
    EXPECT_EQ(frame.span(ATV::cpu::kAtomBodyId)[2], 17);
}

TEST(MolpyExchange, FromMolpyRejectsBodyIdOverflow)
{
    auto fr = positions_only_frame();
    const std::array<std::uint64_t, 3> ids{17, 1ULL << 31, 17};
    molrs::frame_set_column_u64(*fr, "atoms", "body_id", ::rust::Slice<const std::uint64_t>(ids.data(), ids.size()));
    EXPECT_THROW(from_molpy(*fr), std::runtime_error);
}
