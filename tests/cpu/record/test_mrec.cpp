/// @file tests/cpu/record/test_mrec.cpp
/// @brief Unit tests of `cpu::MrecWriter` (cpu/record/mrec.h): the identity
///        columns an append carries, and the molrec `status` section that
///        close() writes (succeeded, a reported failure with the buffer
///        accounting, a refused append).
///
/// The succeeded-status and identity-column tests feed the writer through a
/// `cpu::MrecRecorder` bound to a minimal deterministic LJ `cpu::md::MD`
/// run, as they did in test_mrec_recorder.cpp; the failure tests drive the
/// writer directly. Serial, sub-second, no MPI, tmp stores only.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/record/mrec.h"
#include "atomiverse/cpu/record/mrec_recorder.h"
#include "atomiverse/molpy.hpp"

using namespace ATV;

namespace {

// ── Deterministic LJ fixture (same as test_mrec_recorder.cpp) ─────────────

constexpr int kN = 10;           // atoms
constexpr double kEps = 0.0104;  // [eV]
constexpr double kSigma = 3.4;   // [Å]
constexpr double kCutoff = 6.0;  // [Å]
constexpr double kSkin = 0.3;    // [Å]
constexpr double kDt = 1.0;      // [fs]
constexpr double kSpacing = 3.8; // [Å]
constexpr double kBox = 30.0;    // [Å]

/// @brief Two rows of five argon atoms in a 30 Å cubic box (Z = 18).
cpu::Frame make_lj_frame() {
    cpu::Frame frame(kN);
    for (int i = 0; i < kN; ++i) {
        const int col = i % 5;
        const int row = i / 5;
        frame.span(ATV::kAtom_x)[i] = 8.0 + kSpacing * static_cast<double>(col);
        frame.span(ATV::kAtom_y)[i] =
            10.0 + kSpacing * static_cast<double>(row);
        frame.span(ATV::kAtom_z)[i] = 15.0;
        frame.span(ATV::kAtom_mass)[i] = 39.948;
        frame.span(ATV::kAtom_atomic_number)[i] = 18; // argon
    }
    frame.box = ATV::cpu::Box::cubic(kBox);
    return frame;
}

/// @brief Mount the fixture's force recipe + integrator on `sim`.
void mount_lj(cpu::md::MD& sim) {
    sim.on(ATV::md::Phase::force)
        .add(cpu::md::NeighborList<>{kCutoff, kSkin}, -10);
    sim.on(ATV::md::Phase::force).add(cpu::PairLJCut{kEps, kSigma, kCutoff}, 0);
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
}

/// @brief Fresh tmp store path for one test, pre-cleaned.
std::string fresh_tmp_store(const char* name) {
    const auto p = std::filesystem::temp_directory_path() / name;
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    return p.string();
}

void remove_store(const std::string& path) {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
}

} // namespace

namespace {

/// @brief Which per-atom identity columns a fixture carries.
enum class Identity { TypeOnly, SpeciesOnly, Both };

/// @brief Eight atoms on a 4 Å line (single-type LJ, which reads no identity
///        column), with only the identity columns `which` names: a
///        coarse-grained frame has the force-field type only, a QM geometry
///        the species only.
cpu::Frame make_identity_frame(Identity which) {
    constexpr int n = 8;
    cpu::Frame frame(n);
    for (int i = 0; i < n; ++i) {
        frame.span(ATV::kAtom_x)[i] = 2.0 + 4.0 * static_cast<double>(i);
        frame.span(ATV::kAtom_y)[i] = 5.0;
        frame.span(ATV::kAtom_z)[i] = 5.0;
        frame.span(ATV::kAtom_vx)[i] = 0.001 * static_cast<double>(i);
        frame.span(ATV::kAtom_mass)[i] = 12.0 + static_cast<double>(i % 2);
        frame.span(ATV::kAtom_type)[i] = i % 3;              // 0, 1, 2
        frame.span(ATV::kAtom_atomic_number)[i] = 6 + i % 2; // C, N
    }
    if (which == Identity::SpeciesOnly)
        frame.block("atoms").erase(ATV::kAtom_type.key);
    if (which == Identity::TypeOnly)
        frame.block("atoms").erase(ATV::kAtom_atomic_number.key);
    frame.box = ATV::cpu::Box::cubic(kBox);
    return frame;
}

bool has_atoms_column(const molrs::FrameRef& fr, const char* col) {
    for (const auto& c : molrs::frame_block_columns(fr, "atoms"))
        if (std::string(c.data(), c.size()) == col)
            return true;
    return false;
}

/// @brief Record two free-flight steps of `which` and check frame 0: the
///        store carries exactly the identity columns the Frame had, and
///        `cpu::from_molpy` restores them (absent stays absent).
void check_identity_round_trip(Identity which, const char* store) {
    const std::string path = fresh_tmp_store(store);
    {
        cpu::Frame frame = make_identity_frame(which);
        cpu::md::MD sim;
        mount_lj(sim);
        sim.set_record(cpu::MrecRecorder{path, /*freq=*/1});
        sim.build();
        sim.run(frame, /*n_steps=*/2);
    }
    const bool want_type = which != Identity::SpeciesOnly;
    const bool want_z = which != Identity::TypeOnly;
    auto fr = molrs::read_mrec_trajectory_frame({path.data(), path.size()}, 0);
    EXPECT_EQ(has_atoms_column(*fr, "type_id"), want_type);
    EXPECT_EQ(has_atoms_column(*fr, "atomic_number"), want_z);
    if (want_type) {
        auto t = molrs::frame_column_u64(*fr, "atoms", "type_id");
        ASSERT_EQ(t.size(), 8u);
        for (std::size_t i = 0; i < 8; ++i)
            EXPECT_EQ(t[i], i % 3) << "row " << i;
    }
    if (want_z) {
        auto z = molrs::frame_column_u64(*fr, "atoms", "atomic_number");
        ASSERT_EQ(z.size(), 8u);
        for (std::size_t i = 0; i < 8; ++i)
            EXPECT_EQ(z[i], 6 + i % 2) << "row " << i;
    }
    // Reading the trajectory back through the strict boundary restores both
    // meanings, each in its own column.
    cpu::Frame back = cpu::from_molpy(*fr);
    ASSERT_EQ(back.nlocal(), 8);
    EXPECT_EQ(back.has("atoms", ATV::kAtom_type.key), want_type);
    EXPECT_EQ(back.has("atoms", ATV::kAtom_atomic_number.key), want_z);
    // Store rows are in tag order, which is the fixture's row order.
    for (int i = 0; i < 8; ++i) {
        if (want_type)
            EXPECT_EQ(back.span(ATV::kAtom_type)[i], i % 3) << "row " << i;
        if (want_z)
            EXPECT_EQ(back.span(ATV::kAtom_atomic_number)[i], 6 + i % 2)
                << "row " << i;
    }
    remove_store(path);
}

/// @brief The store's molrec `status` document (Zarr v3 group attributes).
std::string read_status(const std::string& path) {
    std::ifstream in(std::filesystem::path(path) / "status" / "zarr.json");
    return std::string(std::istreambuf_iterator<char>(in), {});
}

} // namespace

// ── Identity columns: exactly what the Frame carries ─────────────────────

// A coarse-grained frame carries the force-field type only, a QM geometry
// the species only; the store carries exactly the identity columns the
// Frame had, and `cpu::from_molpy` restores them (absent stays absent).
TEST(MrecWriter, AppendWritesExactlyTheIdentityColumnsTheFrameCarries) {
    {
        SCOPED_TRACE("type only");
        check_identity_round_trip(Identity::TypeOnly, "atv_mrec_cpu_type.mrec");
    }
    {
        SCOPED_TRACE("species only");
        check_identity_round_trip(Identity::SpeciesOnly, "atv_mrec_cpu_z.mrec");
    }
    {
        SCOPED_TRACE("both");
        check_identity_round_trip(Identity::Both, "atv_mrec_cpu_both.mrec");
    }
}

// ── Run status ───────────────────────────────────────────────────────────

// close() ends the store with the molrec status section: the CPU recorder
// appends synchronously, so the run succeeded with every frame written and
// there is no buffer to account for.
TEST(MrecWriter, CloseWritesSucceededStatusWithFrameCount) {
    const std::string path = fresh_tmp_store("atv_mrec_cpu_status.mrec");
    {
        cpu::Frame frame = make_lj_frame();
        cpu::md::MD sim;
        mount_lj(sim);
        sim.set_record(cpu::MrecRecorder{path, /*freq=*/2});
        sim.build();
        sim.run(frame, /*n_steps=*/5); // frames at steps 0, 2, 4
    }
    const std::string status = read_status(path);
    EXPECT_NE(status.find(R"("node_type":"group")"), std::string::npos)
        << status;
    EXPECT_NE(status.find(R"("state":"succeeded")"), std::string::npos)
        << status;
    EXPECT_NE(status.find(R"("frames_written":3)"), std::string::npos)
        << status;
    EXPECT_EQ(status.find(R"("buffer")"), std::string::npos) << status;
    EXPECT_EQ(status.find(R"("error")"), std::string::npos) << status;
    // The status group sits beside the trajectory without disturbing it.
    auto fr = molrs::read_mrec_trajectory_frame({path.data(), path.size()}, 2);
    EXPECT_EQ(molrs::frame_column_f64(*fr, "atoms", "x").size(),
              static_cast<std::size_t>(kN));
    remove_store(path);
}

// A producer-reported failure and buffer accounting land in the status
// section: state failed, the error message JSON-escaped verbatim, and the
// buffer object; the frames that landed stay readable.
TEST(MrecWriter, CloseWritesFirstReportedFailureAndBufferStatus) {
    const std::string path = fresh_tmp_store("atv_mrec_cpu_failed.mrec");
    cpu::Frame frame = make_lj_frame();
    {
        cpu::MrecWriter writer(path, /*flush_every=*/0, /*durable=*/false);
        writer.append(frame, 0, 0.0, false);
        writer.append(frame, 5, 0.0, false);
        writer.set_failed("disk \"full\"\non /x");
        writer.set_failed("a later failure does not replace the first");
        cpu::MrecBufferStatus buffer;
        buffer.budget_bytes = 4096;
        buffer.frame_bytes = 1024;
        buffer.peak_bytes = 3072;
        buffer.blocked_episodes = 7;
        buffer.blocked_seconds = 0.25;
        writer.set_buffer_status(buffer);
        writer.close();
        EXPECT_EQ(writer.committed(), 2u);
    }
    const std::string status = read_status(path);
    EXPECT_NE(status.find(R"("state":"failed")"), std::string::npos) << status;
    EXPECT_NE(status.find(R"("frames_written":2)"), std::string::npos)
        << status;
    EXPECT_NE(status.find(R"("type":"WriteError")"), std::string::npos)
        << status;
    EXPECT_NE(status.find(R"("message":"disk \"full\"\non /x")"),
              std::string::npos)
        << status;
    EXPECT_EQ(status.find("later failure"), std::string::npos) << status;
    EXPECT_NE(status.find(R"("buffer":{"budget_bytes":4096,"frame_bytes":1024,)"
                          R"("peak_bytes":3072,"blocked_episodes":7,)"
                          R"("blocked_seconds":0.25})"),
              std::string::npos)
        << status;
    auto fr = molrs::read_mrec_trajectory_frame({path.data(), path.size()}, 1);
    EXPECT_EQ(molrs::frame_column_f64(*fr, "atoms", "x").size(),
              static_cast<std::size_t>(kN));
    remove_store(path);
}

// An append molpy refuses (a step that does not increase) throws on the
// caller's thread and marks the run failed: the store keeps the frame that
// landed and its status names the store.
TEST(MrecWriter, AppendRejectsNonIncreasingStepAndMarksRunFailed) {
    const std::string path = fresh_tmp_store("atv_mrec_cpu_bad_append.mrec");
    cpu::Frame frame = make_lj_frame();
    {
        cpu::MrecWriter writer(path, /*flush_every=*/0, /*durable=*/false);
        writer.append(frame, 3, 0.0, false);
        EXPECT_THROW(writer.append(frame, 3, 0.0, false), std::runtime_error);
        EXPECT_FALSE(writer.failure().empty());
        EXPECT_NE(writer.failure().find(path), std::string::npos)
            << writer.failure();
        writer.close();
        EXPECT_EQ(writer.appended(), 1u);
    }
    const std::string status = read_status(path);
    EXPECT_NE(status.find(R"("state":"failed")"), std::string::npos) << status;
    EXPECT_NE(status.find(R"("frames_written":1)"), std::string::npos)
        << status;
    EXPECT_NE(status.find(R"("type":"WriteError")"), std::string::npos)
        << status;
    remove_store(path);
}
