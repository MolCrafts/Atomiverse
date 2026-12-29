/// @file tests/cpu/planewave/internal/test_upf_reader.cpp
/// @brief Unit tests of `cpu::pw::internal::read_upf_v1`
///        (cpu/planewave/internal/upf_reader.h): parsing into Ha units and
///        admission errors.
#include "atomiverse/cpu/planewave/internal/paw_data.h"
#include "atomiverse/cpu/planewave/internal/upf_reader.h"
#include "cpu/record/mrec_helpers.h"
#include "support/data_path.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>

using namespace ATV;
using namespace ATV::cpu::pw::internal;

TEST(UpfReader, ReadUpfV1ParsesMinimalNcFileInHartreeUnits)
{
    const std::string tmpfile = atv_test::fresh_tmp_store("atv_test_minimal.upf");
    {
        std::ofstream o(tmpfile);
        o << "<UPF version=\"1.0\">\n";
        o << "<PP_HEADER element=\"Si\" pseudo_type=\"NC\" z_valence=\"4\" "
             "l_max=\"1\" />\n";
        o << "<PP_MESH>\n  <PP_R>\n";
        o << "0.0 0.5 1.0 1.5 2.0\n";
        o << "  </PP_R>\n  <PP_RAB>\n";
        o << "0.5 0.5 0.5 0.5 0.5\n";
        o << "  </PP_RAB>\n</PP_MESH>\n";
        o << "<PP_LOCAL>\n";
        o << "-2.0 -2.0 -2.0 -2.0 -2.0\n";
        o << "</PP_LOCAL>\n";
        o << "<PP_RHOATOM>\n";
        o << "0.1 0.2 0.3 0.4 0.5\n";
        o << "</PP_RHOATOM>\n";
        o << "<PP_NONLOCAL>\n";
        o << "  <PP_BETA angular_momentum=\"0\" cutoff_radius_index=\"3\">\n";
        o << "  0.1 0.2 0.3 0.4 0.5\n";
        o << "  </PP_BETA>\n";
        o << "  <PP_DIJ>\n  0.5\n  </PP_DIJ>\n";
        o << "</PP_NONLOCAL>\n";
        o << "</UPF>\n";
    }

    auto upf = read_upf_v1(tmpfile);
    EXPECT_EQ(upf.atomic_number, 14);
    EXPECT_EQ(upf.z_val, 4);
    EXPECT_DOUBLE_EQ(upf.v_loc.back(), -1.0);
    EXPECT_DOUBLE_EQ(upf.d_ij[0], 0.25);
    EXPECT_EQ(upf.l_max, 1);
    EXPECT_EQ(upf.r.size(), 5u);
    EXPECT_EQ(upf.rab, std::vector<AccReal>(5, 0.5));
    EXPECT_EQ(upf.v_loc.size(), 5u);
    EXPECT_EQ(upf.rho_atom.size(), 5u);
    EXPECT_GE(upf.kb.size(), 1u);
    EXPECT_EQ(upf.kb[0].l, 0);
    EXPECT_EQ(upf.kb[0].beta.size(), 3u);
    EXPECT_EQ(upf.kb[0].radial_points, 3u);

    atv_test::remove_store(tmpfile);
}

namespace
{
const std::string positional = R"(<PP_INFO>
Example <PP_HEADER> and <PP_NLCC> are prose
</PP_INFO>
<PP_HEADER>
0 Version
Si Element
NC Type
F NLCC
   SLA  PZ   NOGX NOGC
4D0 valence
-12.3 energy
30 120 cutoffs
1 lmax
4 mesh
2 3 counts
Wavefunctions
3P 1 1.5
3S 0 2
</PP_HEADER>
<PP_MESH>
<PP_R>
0 .5 1 1.5
</PP_R>
<PP_RAB>
.5 .5 .5 .5
</PP_RAB>
</PP_MESH>
<PP_LOCAL>
-8d0 -6
-4 -2
</PP_LOCAL>
<PP_NONLOCAL>
<PP_BETA>
1 0 Beta L
3
1 2 3
1.5 1.5
3S
</PP_BETA>
<PP_BETA>
2 0 Beta L
4
4 5 6 7
</PP_BETA>
<PP_BETA>
3 0 Beta L
3
7 8 9
</PP_BETA>
<PP_DIJ>
3 entries
2 1 -2D-1
2 3 4
1 1 6
</PP_DIJ>
</PP_NONLOCAL>
<PP_PSWFC>
3P 1 1.5
8 7 6 5
3S 0 2
4 3 2 1
</PP_PSWFC>
<PP_RHOATOM>
0 1 2 3
</PP_RHOATOM>
)";

// One fixture file per test and process: ctest runs these tests in parallel
// processes, and a shared name let one test delete another's file.
std::string nc_fixture_path()
{
    return std::string("/tmp/atv_test_nc_admission_") +
           ::testing::UnitTest::GetInstance()->current_test_info()->name() + "_" + std::to_string(::getpid()) + ".upf";
}

void write_nc_fixture(const std::string& header, const std::string& extra = "")
{
    std::ofstream out(nc_fixture_path());
    out << "<UPF>\n<PP_HEADER " << header << "/>\n"
        << "<PP_MESH>\n<PP_R>\n0 .5 1\n</PP_R>\n"
        << "<PP_RAB>\n.5 .5 .5\n</PP_RAB>\n</PP_MESH>\n"
        << "<PP_LOCAL>\n-2 -2 -2\n</PP_LOCAL>\n"
        << extra << "\n</UPF>\n";
}
} // namespace

TEST(UpfReader, ReadUpfV1ExpandsSparseCouplingsLikeDenseXml)
{
    std::ofstream(nc_fixture_path()) << positional;
    const auto data = read_upf_v1(nc_fixture_path());
    std::ofstream(nc_fixture_path()) << R"(<UPF>
<PP_HEADER element="Si" pseudo_type="NC" z_valence="4" l_max="1"/>
<PP_MESH>
<PP_R>
0 .5 1 1.5
</PP_R>
<PP_RAB>
.5 .5 .5 .5
</PP_RAB>
</PP_MESH>
<PP_LOCAL>
-8 -6 -4 -2
</PP_LOCAL>
<PP_NONLOCAL>
<PP_BETA.1 angular_momentum="0" cutoff_radius_index="3">
1 2 3 0
</PP_BETA.1>
<PP_BETA.2 angular_momentum="0" cutoff_radius_index="4">
4 5 6 7
</PP_BETA.2>
<PP_BETA.3 angular_momentum="0" cutoff_radius_index="3">
7 8 9 0
</PP_BETA.3>
<PP_DIJ>
6 -.2 0 -.2 0 4 0 4 0
</PP_DIJ>
</PP_NONLOCAL>
<PP_PSWFC>
<PP_CHI.1 l="1" occupation="1.5">
8 7 6 5
</PP_CHI.1>
<PP_CHI.2 l="0" occupation="2">
4 3 2 1
</PP_CHI.2>
</PP_PSWFC>
<PP_RHOATOM>
0 1 2 3
</PP_RHOATOM>
</UPF>
)";
    const auto xml = read_upf_v1(nc_fixture_path());
    std::remove(nc_fixture_path().c_str());
    EXPECT_EQ(data.atomic_number, 14);
    EXPECT_EQ(data.z_val, 4);
    EXPECT_EQ(data.l_max, 1);
    EXPECT_EQ(data.r, xml.r);
    EXPECT_EQ(data.rab, xml.rab);
    EXPECT_EQ(data.v_loc, xml.v_loc);
    EXPECT_EQ(data.v_loc.front(), -4);
    EXPECT_EQ(data.rho_atom, xml.rho_atom);
    EXPECT_EQ(data.chi, xml.chi);
    EXPECT_EQ(data.lchi, xml.lchi);
    EXPECT_EQ(data.oc, xml.oc);
    ASSERT_EQ(data.kb.size(), 3u);
    ASSERT_EQ(xml.kb.size(), data.kb.size());
    for (std::size_t index = 0; index < data.kb.size(); ++index)
    {
        EXPECT_EQ(data.kb[index].beta, xml.kb[index].beta);
        EXPECT_EQ(data.kb[index].l, xml.kb[index].l);
        EXPECT_EQ(data.kb[index].radial_points, index == 1 ? 4u : 3u);
    }
    EXPECT_EQ(data.d_ij, xml.d_ij);
    EXPECT_EQ(data.d_ij, (std::vector<AccReal>{3, -.1, 0, -.1, 0, 2, 0, 2, 0}));
}

TEST(UpfReader, ReadUpfV1AcceptsLocalOnlyWithoutOrbitals)
{
    auto text = positional;
    text.replace(text.find("2 3 counts"), 3, "0 0");
    text.erase(text.find("3P 1"), text.find("</PP_HEADER>") - text.find("3P 1"));
    const auto start = text.find("<PP_BETA>");
    text.replace(start, text.find("</PP_PSWFC>") - start, "</PP_NONLOCAL>\n<PP_PSWFC>\n");
    std::ofstream(nc_fixture_path()) << text;
    const auto data = read_upf_v1(nc_fixture_path());
    std::remove(nc_fixture_path().c_str());
    EXPECT_TRUE(data.kb.empty());
    EXPECT_TRUE(data.d_ij.empty());
    EXPECT_TRUE(data.chi.empty());
}

TEST(UpfReader, ReadUpfV1RejectsMalformedPositionalRecords)
{
    const std::pair<std::string, std::string> changes[] = {
        {"NC Type", "US Type"},
        {"F NLCC", "T NLCC"},
        {"Si Element", "Xx"},
        {"4D0", "4.5"},
        {"4 mesh", "999999999999 mesh"},
        {"4 mesh", "-3"},
        {"2 3 counts", "-1 3"},
        {"2 3 counts", "2 2147483647"},
        {"3P 1 1.5", "3P 1 nan"},
        {"3P 1 1.5", "3P 3 1"},
        {"0 .5 1", "0 1 1"},
        {"-8d0", "-8d0junk"},
        {"-4 -2", "-4"},
        {"1 0 Beta", "2 0 Beta"},
        {"2 0 Beta", "2 1 Beta"},
        {"4 5 6 7", "4 5 6 7 8"},
        {"2 1 -2D-1", "0 1 1"},
        {"2 3 4", "1 2 0"},
        {"3 entries", "2 entries"},
        {"8 7 6 5", "8 7 inf 5"},
        {"</PP_R>", "</PP_R>\n<PP_ADDINFO/>"},
        {"</PP_LOCAL>", "</PP_LOCAL>\n<PP_LOCAL>\n1 2 3 4\n</PP_LOCAL>"},
        {"</PP_RHOATOM>", ""},
        {"</PP_RHOATOM>", "</PP_RHOATOM>\n<PP_PAW/>"},
        {"<PP_HEADER>\n0", "<PP_HEADER broken>\n0"}};
    for (const auto& [before, after] : changes)
    {
        SCOPED_TRACE(::testing::Message() << before << " -> " << after);
        auto text = positional;
        text.replace(text.find(before), before.size(), after);
        std::ofstream(nc_fixture_path()) << text;
        EXPECT_THROW(read_upf_v1(nc_fixture_path()), std::invalid_argument);
    }
    std::remove(nc_fixture_path().c_str());
}

TEST(UpfReader, ReadUpfV1RejectsUnknownIdentityAndNonIntegralValence)
{
    for (const auto& header :
         {R"(element="Si" z_valence="4")", R"(element="Si" pseudo_type="US" z_valence="4")",
          R"(element="Si" pseudo_type="PAW" z_valence="4")",
          R"(element="NoSuchElement" pseudo_type="NC" z_valence="4")", R"(pseudo_type="NC" z_valence="4")",
          R"(element="Si" pseudo_type="NC" z_valence="4.5")", R"(element="Si" pseudo_type="NC" z_valence="15")",
          R"(element="Si" pseudo_type="NC" z_valence="nan")"})
    {
        SCOPED_TRACE(header);
        write_nc_fixture(header);
        EXPECT_THROW(read_upf_v1(nc_fixture_path()), std::invalid_argument);
    }
    std::remove(nc_fixture_path().c_str());
}

TEST(UpfReader, ReadUpfV1ReadsPhysicalCoreDensity)
{
    write_nc_fixture("element=\"Si\" pseudo_type=\"NC\" z_valence=\"4\" "
                     "core_correction=\"T\"",
                     "<PP_NLCC size=\"3\">\n3 2 -0.125\n</PP_NLCC>");
    const auto data = read_upf_v1(nc_fixture_path());
    std::remove(nc_fixture_path().c_str());
    EXPECT_EQ(data.rho_core, (std::vector<ATV::AccReal>{3, 2, -.125}));
    EXPECT_TRUE(data.rho_atom.empty());
    EXPECT_EQ(data.z_val, 4);
}

TEST(UpfReader, ReadUpfV1RejectsInconsistentCoreDensity)
{
    const std::string header = "element=\"Si\" pseudo_type=\"NC\" "
                               "z_valence=\"4\" core_correction=\"T\"";
    for (const auto& section :
         {"", "<PP_NLCC>\n1 2\n</PP_NLCC>", "<PP_NLCC>\n1 nan 2\n</PP_NLCC>", "<PP_NLCC size=\"4\">\n1 2 3\n</PP_NLCC>",
          "<PP_NLCC>\n1 2 3", "<PP_NLCC/>", "<PP_NLCC>\n1 2 3\n</PP_NLCC>\n<PP_NLCC>\n1 2 3\n</PP_NLCC>"})
    {
        SCOPED_TRACE(section);
        write_nc_fixture(header, section);
        EXPECT_THROW(read_upf_v1(nc_fixture_path()), std::invalid_argument);
    }
    write_nc_fixture("element=\"Si\" pseudo_type=\"NC\" z_valence=\"4\" "
                     "core_correction=\"maybe\"",
                     "<PP_NLCC>\n1 2 3\n</PP_NLCC>");
    EXPECT_THROW(read_upf_v1(nc_fixture_path()), std::invalid_argument);
    std::remove(nc_fixture_path().c_str());
}

TEST(UpfReader, ReadUpfV1RejectsUnsupportedPhysicalChannels)
{
    const std::string nc = R"(element="Si" pseudo_type="NC" z_valence="4" )";
    for (const auto& flag : {"is_ultrasoft=\"T\"", "is_paw=\"true\"", "has_so=\"T\"", "core_correction=\"true\"",
                             "relativistic=\"full\"", "is_coulomb=\"T\""})
    {
        SCOPED_TRACE(flag);
        write_nc_fixture(nc + flag);
        EXPECT_THROW(read_upf_v1(nc_fixture_path()), std::invalid_argument);
    }
    for (const auto& tag :
         {"PP_NLCC", "PP_AUGMENTATION", "PP_SPIN_ORB", "PP_ADDINFO", "PP_PAW", "PP_QIJ", "PP_COULOMB"})
    {
        SCOPED_TRACE(tag);
        write_nc_fixture(nc, std::string("<") + tag + ">\n0 0 0\n</" + tag + ">");
        EXPECT_THROW(read_upf_v1(nc_fixture_path()), std::invalid_argument);
        write_nc_fixture(nc, std::string("<") + tag + "/>");
        EXPECT_THROW(read_upf_v1(nc_fixture_path()), std::invalid_argument);
    }
    std::remove(nc_fixture_path().c_str());
}

TEST(UpfReader, ReadUpfV1RejectsFractionalOrPartialProjectorCutoff)
{
    const std::string nc = R"(element="Si" pseudo_type="NC" z_valence="4")";
    for (const auto& cutoff : {"3.5", "3junk", "-1", "2", "4", "nan"})
    {
        SCOPED_TRACE(cutoff);
        write_nc_fixture(nc, std::string("<PP_NONLOCAL>\n<PP_BETA angular_momentum=\"0\" "
                                         "cutoff_radius_index=\"") +
                                 cutoff +
                                 "\">\n0 .5 "
                                 "1\n</PP_BETA>\n<PP_DIJ>\n2\n</PP_DIJ>\n</PP_NONLOCAL>");
        EXPECT_THROW(read_upf_v1(nc_fixture_path()), std::invalid_argument);
    }
    std::remove(nc_fixture_path().c_str());
}

TEST(UpfReader, ReadUpfV1RejectsInvalidTokensAfterCompleteNumericRows)
{
    const std::string nc = R"(element="Si" pseudo_type="NC" z_valence="4")";
    for (const auto& row : {"-2 -2 -2 garbage", "-2 -2 -2 1e999", "-2 -2 -2 nan"})
    {
        SCOPED_TRACE(row);
        write_nc_fixture(nc, std::string("<PP_LOCAL>\n") + row + "\n</PP_LOCAL>");
        EXPECT_THROW(read_upf_v1(nc_fixture_path()), std::invalid_argument);
    }
    std::remove(nc_fixture_path().c_str());
}

TEST(UpfReader, ReadPawUpfKeepsBothPartialWavesAndSingleAtomicGuess)
{
    // QE 7.6 ld1.x with embedded input. PP_DIJ is in Ry.
    const auto path = atv_test::data_path("pw/He.paw.UPF").string();
    EXPECT_THROW(read_upf_v1(path), std::invalid_argument);
    const auto data = read_paw_upf(path);
    EXPECT_EQ(data.chi.size(), 1u);
    EXPECT_EQ(data.paw->ae.size(), 2u);
    EXPECT_EQ(data.paw->ps.size(), 2u);
    EXPECT_EQ(data.kb[0].radial_points, 643u);
    EXPECT_DOUBLE_EQ(data.d_ij[1], -0.68101780342784668 / 2);
}
