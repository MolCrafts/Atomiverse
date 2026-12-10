/// @file tests/cpu/io/test_frame_writer.cpp
/// @brief Unit tests of the per-frame writers of cpu/io/frame_writer.h:
///        `cpu::write_xyz_frame` and the `cpu::write_mrec_frame` checkpoint
///        door (read back through molpy `read_mrec_frame`).

#include <array>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/io/frame_writer.h"
#include "atomiverse/molpy.hpp"
#include "rust/cxx.h"

namespace {

std::string tmp_path(const char* name) {
    return (std::filesystem::temp_directory_path() / name).string();
}

void remove_path(const std::string& path) {
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

/// A fresh `*.mrec` path: removes whatever a previous run left there.
std::string tmp_mrec(const char* name) {
    auto p = std::filesystem::temp_directory_path() / name;
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    return p.string();
}

} // namespace

// ── write_xyz_frame ────────────────────────────────────────────────────────

TEST(FrameWriter, WriteXyzFrameCreatesFile) {
    const std::string path = tmp_path("atv_molpy_cpu_write_xyz.xyz");
    remove_path(path);
    const std::array<double, 9> box = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    ATV::cpu::write_xyz_frame(path, {1}, {0.0}, {0.0}, {0.0}, box,
                              /*append=*/false);
    EXPECT_TRUE(std::filesystem::exists(path));
    remove_path(path);
}

TEST(FrameWriter, WriteXyzFrameRejectsAtomicNumberWithoutSymbol) {
    const std::string path = tmp_path("atv_molpy_cpu_write_xyz_bad.xyz");
    remove_path(path);
    const std::array<double, 9> box = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    // kAtom_atomic_number carries Z: a negative value has no atomic-number spelling
    // and is refused before it crosses; Z > 118 is molpy's refusal.
    EXPECT_THROW(ATV::cpu::write_xyz_frame(path, {-1}, {0.0}, {0.0}, {0.0}, box,
                                           /*append=*/false),
                 std::invalid_argument);
    EXPECT_THROW(ATV::cpu::write_xyz_frame(path, {119}, {0.0}, {0.0}, {0.0},
                                           box, /*append=*/false),
                 std::runtime_error);
    remove_path(path);
}

// ── write_mrec_frame ───────────────────────────────────────────────────────
//
// The engine's checkpoint door: one frame + named per-atom fields, replaced
// whole on every call.

TEST(FrameWriter, WriteMrecFrameReplacesRecordWithItsFields) {
    const std::string path = tmp_mrec("atv_cpu_write_mrec_frame.mrec");
    const std::array<double, 9> box = {5, 0, 0, 0, 5, 0, 0, 0, 5};
    ATV::cpu::write_mrec_frame(path, {8, 1}, {0.0, 1.0}, {0.5, 0.25},
                               {0.0, -1.0}, box, {"q", "w"},
                               {-0.8, 0.4, 1.0, 2.0});
    ATV::cpu::write_mrec_frame(path, {8, 1}, {0.0, 1.0}, {0.5, 0.25},
                               {0.0, -1.0}, box, {"q", "w"},
                               {-0.6, 0.3, 3.0, 4.0});
    auto fr = molrs::read_mrec_frame({path.data(), path.size()});
    const auto zr = molrs::frame_column_u64(*fr, "atoms", "atomic_number");
    EXPECT_EQ(std::vector<std::uint64_t>(zr.begin(), zr.end()),
              (std::vector<std::uint64_t>{8, 1}));
    const auto y = molrs::frame_column_f64(*fr, "atoms", "y");
    EXPECT_EQ(std::vector<double>(y.begin(), y.end()),
              (std::vector<double>{0.5, 0.25}));
    const auto q = molrs::frame_column_f64(*fr, "atoms", "q");
    EXPECT_EQ(std::vector<double>(q.begin(), q.end()),
              (std::vector<double>{-0.6, 0.3}));
    const auto w = molrs::frame_column_f64(*fr, "atoms", "w");
    EXPECT_EQ(std::vector<double>(w.begin(), w.end()),
              (std::vector<double>{3.0, 4.0}));
    const auto h = molrs::frame_box(*fr).h;
    EXPECT_EQ(std::vector<double>(h.begin(), h.end()),
              std::vector<double>(box.begin(), box.end()));
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
}

TEST(FrameWriter, WriteMrecFrameRejectsMalformedInput) {
    const std::string path = tmp_mrec("atv_cpu_write_mrec_frame_bad.mrec");
    const std::array<double, 9> box = {5, 0, 0, 0, 5, 0, 0, 0, 5};
    // A field_data length other than n_fields x n_atoms.
    EXPECT_THROW(ATV::cpu::write_mrec_frame(path, {8, 1}, {0.0, 1.0},
                                            {0.0, 0.0}, {0.0, 0.0}, box, {"q"},
                                            {1.0}),
                 std::invalid_argument);
    // A field that would overwrite a coordinate, or one named twice.
    EXPECT_THROW(ATV::cpu::write_mrec_frame(path, {8}, {0.0}, {0.0}, {0.0}, box,
                                            {"x"}, {1.0}),
                 std::invalid_argument);
    EXPECT_THROW(ATV::cpu::write_mrec_frame(path, {8}, {0.0}, {0.0}, {0.0}, box,
                                            {"q", "q"}, {1.0, 2.0}),
                 std::invalid_argument);
    // kAtom_atomic_number carries Z: negative is refused before it crosses, Z > 118
    // by molpy.
    EXPECT_THROW(ATV::cpu::write_mrec_frame(path, {-1}, {0.0}, {0.0}, {0.0},
                                            box, {}, {}),
                 std::invalid_argument);
    EXPECT_THROW(ATV::cpu::write_mrec_frame(path, {119}, {0.0}, {0.0}, {0.0},
                                            box, {}, {}),
                 std::runtime_error);
    // A coordinate count other than the atom count, and a singular cell.
    EXPECT_THROW(ATV::cpu::write_mrec_frame(path, {8}, {0.0, 1.0}, {0.0, 1.0},
                                            {0.0, 1.0}, box, {}, {}),
                 std::runtime_error);
    const std::array<double, 9> singular = {1, 0, 0, 0, 0, 0, 0, 0, 1};
    EXPECT_THROW(ATV::cpu::write_mrec_frame(path, {8}, {0.0}, {0.0}, {0.0},
                                            singular, {}, {}),
                 std::runtime_error);
    EXPECT_FALSE(std::filesystem::exists(path));
}
