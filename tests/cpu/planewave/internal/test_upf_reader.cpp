/// @file tests/cpu/planewave/internal/test_upf_reader.cpp
/// @brief Unit tests of `cpu::pw::internal::read_upf_v1`
///        (cpu/planewave/internal/upf_reader.h): parsing into Ha units and
///        admission errors.
#include "atomiverse/cpu/planewave/internal/upf_reader.h"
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

TEST(UpfReader, ReadUpfV1ParsesMinimalNcFileInHartreeUnits) {
    // Write a minimal valid UPF v1 file
    const char* tmpfile = "/tmp/test_minimal.upf";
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

    std::remove(tmpfile);
}

namespace {
// One fixture file per test and process: ctest runs these tests in parallel
// processes, and a shared name let one test delete another's file.
std::string nc_fixture_path() {
    return std::string("/tmp/atv_test_nc_admission_")
           + ::testing::UnitTest::GetInstance()->current_test_info()->name()
           + "_" + std::to_string(::getpid()) + ".upf";
}

void write_nc_fixture(const std::string& header,
                      const std::string& extra = "") {
    std::ofstream out(nc_fixture_path());
    out << "<UPF>\n<PP_HEADER " << header << "/>\n"
        << "<PP_MESH>\n<PP_R>\n0 .5 1\n</PP_R>\n"
        << "<PP_RAB>\n.5 .5 .5\n</PP_RAB>\n</PP_MESH>\n"
        << "<PP_LOCAL>\n-2 -2 -2\n</PP_LOCAL>\n"
        << extra << "\n</UPF>\n";
}
} // namespace

TEST(UpfReader, ReadUpfV1RejectsUnknownIdentityAndNonIntegralValence) {
    for (const auto& header :
         {"element=\"Si\" z_valence=\"4\"",
          "element=\"Si\" pseudo_type=\"US\" z_valence=\"4\"",
          "element=\"Si\" pseudo_type=\"PAW\" z_valence=\"4\"",
          "element=\"NoSuchElement\" pseudo_type=\"NC\" z_valence=\"4\"",
          "pseudo_type=\"NC\" z_valence=\"4\"",
          "element=\"Si\" pseudo_type=\"NC\" z_valence=\"4.5\"",
          "element=\"Si\" pseudo_type=\"NC\" z_valence=\"15\"",
          "element=\"Si\" pseudo_type=\"NC\" z_valence=\"nan\""}) {
        SCOPED_TRACE(header);
        write_nc_fixture(header);
        EXPECT_THROW(read_upf_v1(nc_fixture_path()), std::invalid_argument);
    }
    std::remove(nc_fixture_path().c_str());
}

TEST(UpfReader, ReadUpfV1PreservesPhysicalCoreSamples) {
    const std::string header = "element=\"Si\" pseudo_type=\"NC\" z_valence=\"4\" "
                               "core_correction=\"T\"";
    const std::string section = "<PP_NLCC>\n3 2 -0.125\n</PP_NLCC>";
    write_nc_fixture(header, section);
    const auto data = read_upf_v1(nc_fixture_path());
    EXPECT_EQ(data.rho_core, (std::vector<ATV::AccReal>{3, 2, -.125}));
    EXPECT_TRUE(data.rho_atom.empty());
    EXPECT_EQ(data.z_val, 4);
    std::remove(nc_fixture_path().c_str());
}

TEST(UpfReader, ReadUpfV1RejectsInconsistentCoreSections) {
    const std::string header = "element=\"Si\" pseudo_type=\"NC\" z_valence=\"4\" "
                               "core_correction=\"T\"";
    for (const auto& section :
         {"<PP_NLCC>\n1 2\n</PP_NLCC>", "<PP_NLCC>\n1 nan 2\n</PP_NLCC>",
          "<PP_NLCC size=\"4\">\n1 2 3\n</PP_NLCC>", "<PP_NLCC>\n1 2 3",
          "<PP_NLCC>\n1 2 3\n</PP_NLCC>\n<PP_NLCC>\n1 2 3\n</PP_NLCC>"}) {
        write_nc_fixture(header, section);
        EXPECT_THROW(read_upf_v1(nc_fixture_path()), std::invalid_argument);
    }
    std::remove(nc_fixture_path().c_str());
}

TEST(UpfReader, ReadUpfV1RejectsUnsupportedPhysicalChannels) {
    const std::string nc = "element=\"Si\" pseudo_type=\"NC\" z_valence=\"4\" ";
    for (const auto& flag :
         {"is_ultrasoft=\"T\"", "is_paw=\"true\"", "has_so=\"T\"",
          "core_correction=\"true\"", "relativistic=\"full\""}) {
        SCOPED_TRACE(flag);
        write_nc_fixture(nc + flag);
        EXPECT_THROW(read_upf_v1(nc_fixture_path()), std::invalid_argument);
    }
    for (const auto& tag : {"PP_NLCC", "PP_AUGMENTATION", "PP_SPIN_ORB"}) {
        SCOPED_TRACE(tag);
        write_nc_fixture(nc,
                         std::string("<") + tag + ">\n0 0 0\n</" + tag + ">");
        EXPECT_THROW(read_upf_v1(nc_fixture_path()), std::invalid_argument);
        write_nc_fixture(nc, std::string("<") + tag + "/>");
        EXPECT_THROW(read_upf_v1(nc_fixture_path()), std::invalid_argument);
    }
    std::remove(nc_fixture_path().c_str());
}

TEST(UpfReader, ReadUpfV1RejectsFractionalOrPartialProjectorCutoff) {
    const std::string nc = "element=\"Si\" pseudo_type=\"NC\" z_valence=\"4\"";
    for (const auto& cutoff : {"3.5", "3junk", "-1", "2", "4", "nan"}) {
        SCOPED_TRACE(cutoff);
        write_nc_fixture(
            nc, std::string("<PP_NONLOCAL>\n<PP_BETA angular_momentum=\"0\" "
                            "cutoff_radius_index=\"")
                    + cutoff
                    + "\">\n0 .5 "
                      "1\n</PP_BETA>\n<PP_DIJ>\n2\n</PP_DIJ>\n</PP_NONLOCAL>");
        EXPECT_THROW(read_upf_v1(nc_fixture_path()), std::invalid_argument);
    }
    std::remove(nc_fixture_path().c_str());
}

TEST(UpfReader, ReadUpfV1RejectsInvalidTokensAfterCompleteNumericRows) {
    const std::string nc = "element=\"Si\" pseudo_type=\"NC\" z_valence=\"4\"";
    for (const auto& row :
         {"-2 -2 -2 garbage", "-2 -2 -2 1e999", "-2 -2 -2 nan"}) {
        SCOPED_TRACE(row);
        write_nc_fixture(nc,
                         std::string("<PP_LOCAL>\n") + row + "\n</PP_LOCAL>");
        EXPECT_THROW(read_upf_v1(nc_fixture_path()), std::invalid_argument);
    }
    std::remove(nc_fixture_path().c_str());
}
