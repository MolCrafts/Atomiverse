/// @file tests/cpu/io/test_extxyz.cpp
/// @brief Unit tests of `cpu::load_extxyz` (cpu/io/extxyz.h): (ext)XYZ
///        loading through molpy.
///
/// Small deterministic inline fixtures only (no external file dependency):
/// correct atom count / box from the Lattice= header / per-atom type = Z, a
/// file lacking a Lattice= header throws a named exception -- no fallback
/// box -- and unreadable or corrupt paths throw std::runtime_error naming the
/// path instead of aborting in Rust.

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include <unistd.h>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/io/extxyz.h"
#include "atomiverse/cpu/units/frame.h"

using ATV::cpu::Frame;
using ATV::cpu::load_extxyz;

namespace {

// Write `content` to a unique temp file and return its path.
std::string write_temp(const std::string& tag, const std::string& content) {
    const std::string path = (std::filesystem::temp_directory_path()
                              / ("atv_extxyz_" + tag + ".xyz"))
                                 .string();
    std::ofstream out(path);
    out << content;
    out.close();
    return path;
}

} // namespace

// ── small deterministic inline fixture ─────────────────────────────────────
TEST(Extxyz, LoadExtxyzReadsAtomsBoxAndAtomicNumbers) {
    // 3 atoms (O, H, H) in an orthorhombic box via a Lattice= header.
    const std::string xyz = "3\n"
                            "Lattice=\"5.0 0.0 0.0 0.0 6.0 0.0 0.0 0.0 7.0\" "
                            "Properties=species:S:1:pos:R:3 pbc=\"T T T\"\n"
                            "O 0.0 0.0 0.0\n"
                            "H 0.9 0.0 0.0\n"
                            "H -0.3 0.85 0.0\n";
    const std::string path = write_temp("inline", xyz);

    Frame f = load_extxyz(path, "electronic");
    std::remove(path.c_str());

    ASSERT_EQ(f.nlocal(), 3);
    EXPECT_EQ(f.span(ATV::kAtom_atomic_number)[0], 8); // O
    EXPECT_EQ(f.span(ATV::kAtom_atomic_number)[1], 1); // H
    EXPECT_EQ(f.span(ATV::kAtom_atomic_number)[2], 1); // H

    EXPECT_NEAR(f.box.length(0), 5.0, 1e-6);
    EXPECT_NEAR(f.box.length(1), 6.0, 1e-6);
    EXPECT_NEAR(f.box.length(2), 7.0, 1e-6);

    EXPECT_EQ(f.span(ATV::kAtom_x)[1], ATV::StorageReal(0.9));
    EXPECT_EQ(f.span(ATV::kAtom_y)[2], ATV::StorageReal(0.85));
}

// ── missing Lattice header throws, no fallback box ─────────────────
TEST(Extxyz, LoadExtxyzRejectsMissingLattice) {
    const std::string xyz = "2\n"
                            "Properties=species:S:1:pos:R:3\n"
                            "O 0.0 0.0 0.0\n"
                            "H 0.9 0.0 0.0\n";
    const std::string path = write_temp("nolattice", xyz);

    EXPECT_THROW(load_extxyz(path, "electronic"), std::runtime_error);
    std::remove(path.c_str());
}

TEST(Extxyz,
     LoadExtxyzKeepsLatticeVectorsAsBoxColumnsWithoutRotatingPositions) {
    const std::string xyz = "1\nLattice=\"4 0 0 1.5 5 0 0.2 0.7 6\" "
                            "Properties=species:S:1:pos:R:3\nH 1.33 1.78 2.4\n";
    const auto path = write_temp("tilted", xyz);
    const auto frame = load_extxyz(path, "electronic");
    std::remove(path.c_str());
    const auto& h = frame.box.cell();
    EXPECT_DOUBLE_EQ(h(0, 1), 1.5);
    EXPECT_DOUBLE_EQ(h(1, 0), 0.0);
    EXPECT_DOUBLE_EQ(h(0, 2), 0.2);
    EXPECT_DOUBLE_EQ(h(1, 2), 0.7);
    const auto frac =
        frame.box.inv_cell()
        * ATV::Vec3{frame.span(ATV::kAtom_x)[0], frame.span(ATV::kAtom_y)[0],
                    frame.span(ATV::kAtom_z)[0]};
    EXPECT_NEAR(frac[0], 0.2, 1e-12);
    EXPECT_NEAR(frac[1], 0.3, 1e-12);
    EXPECT_NEAR(frac[2], 0.4, 1e-12);
}

TEST(Extxyz, LoadExtxyzLabelsSourceUnitsWithoutRescaling) {
    const auto path =
        write_temp("units", "1\nLattice=\"5 0 0 0 5 0 0 0 5\" "
                            "Properties=species:S:1:pos:R:3\nH 1 0 0\n");
    auto f = load_extxyz(path, "electronic");
    EXPECT_EQ(ATV::units::frame_profile(f), "electronic");
    EXPECT_DOUBLE_EQ(f.span(ATV::kAtom_x)[0], 1.);
    EXPECT_NEAR(ATV::units::convert(f, "si").span(ATV::kAtom_x)[0], 1.e-10,
                1e-24);
    std::remove(path.c_str());
}

// ── unreadable and corrupt paths ───────────────────────────────────────────
//
// The loader rejects an unreadable path on the C++ side first, so the
// message names the path in Atomiverse's own wording.
TEST(Extxyz, LoadExtxyzRejectsMissingPathNamingIt) {
    const std::string path =
        (std::filesystem::temp_directory_path() / "atv_no_such_file_extxyz.xyz")
            .string();
    ASSERT_FALSE(std::filesystem::exists(path));

    try {
        ATV::cpu::load_extxyz(path, "electronic");
        FAIL() << "load_extxyz did not throw on a nonexistent path";
    } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("cpu::load_extxyz"), std::string::npos) << msg;
        EXPECT_NE(msg.find("cannot read"), std::string::npos) << msg;
        EXPECT_NE(msg.find(path), std::string::npos) << msg;
    }
}

TEST(Extxyz, LoadExtxyzRejectsDirectory) {
    const std::string dir = std::filesystem::temp_directory_path().string();
    EXPECT_THROW(ATV::cpu::load_extxyz(dir), std::runtime_error);
}

// molpy `read_xyz` returns `Result`, so a parse failure is a
// `rust::Error` (not a Rust `panic!`, which cxx would turn into an abort),
// and `load_extxyz` rethrows it as a `std::runtime_error` naming the path.
TEST(Extxyz, LoadExtxyzRejectsCorruptFileNamingPath) {
    const auto path = std::filesystem::temp_directory_path()
                      / ("atv_corrupt_" + std::to_string(::getpid()) + ".xyz");
    {
        std::ofstream f(path);
        f << "not-a-number\ngarbage garbage\n@@@\n";
    }
    ASSERT_TRUE(std::filesystem::exists(path));

    try {
        (void)ATV::cpu::load_extxyz(path.string());
        std::filesystem::remove(path);
        FAIL() << "load_extxyz did not throw on a corrupt file";
    } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        std::filesystem::remove(path);
        // The wrapper must name the operation and the file; the bridge
        // message alone does neither.
        EXPECT_NE(msg.find("cpu::load_extxyz"), std::string::npos) << msg;
        EXPECT_NE(msg.find(path.string()), std::string::npos) << msg;
    }
}
