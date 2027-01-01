/// @file tests/cpu/task/test_launcher_gate.cpp
/// @brief Unit tests for `cpu::task::LauncherGate` — the "am I hosted by the
///        MPI launcher?" check.
///
/// Contract under test: `active()` ⇔ marker
/// `ATV_LAUNCHER` present ∧ marker PID == getpid() ∧ MPI initialized ∧
/// world size > 1. The child-process shape (inherited marker, foreign PID)
/// is SILENT; own PID without MPI and a marker that is no PID are errors.
/// This binary never calls MPI_Init, so MPI is uninitialized in every test
/// here. Serial, millisecond-scale, no mpirun.

#include "atomiverse/core/internal/environment.h"
#include <gtest/gtest.h>

#include <sys/types.h>
#include <unistd.h>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/cpu/task/launcher_gate.h"

using Gate = ATV::cpu::task::LauncherGate;

namespace
{

/// @brief Save/restore the ATV_LAUNCHER marker around each test so the
///        suite leaves the process environment exactly as it found it.
///        Named after the class under test; the class itself is `Gate`.
struct LauncherGate : ::testing::Test
{
    void SetUp() override
    {
        const char* prev = ATV::detail::environment("ATV_LAUNCHER");
        had_prev_ = (prev != nullptr);
        if (had_prev_)
            prev_ = prev;
        // NOLINTNEXTLINE(concurrency-mt-unsafe): the test has one thread
        ::unsetenv("ATV_LAUNCHER");
    }

    void TearDown() override
    {
        if (had_prev_)
        {
            // NOLINTNEXTLINE(concurrency-mt-unsafe): the test has one thread
            ::setenv("ATV_LAUNCHER", prev_.c_str(), /*overwrite=*/1);
        }
        else
        {
            // NOLINTNEXTLINE(concurrency-mt-unsafe): the test has one thread
            ::unsetenv("ATV_LAUNCHER");
        }
    }

    /// @brief Construct a gate while capturing stderr; returns the pair
    ///        (active, captured stderr). active() is polled inside the
    ///        capture window so a warning emitted from either the ctor or
    ///        the probe is caught.
    static std::pair<bool, std::string> probe_with_stderr()
    {
        ::testing::internal::CaptureStderr();
        bool is_active = true;
        EXPECT_NO_THROW({
            const Gate gate;
            is_active = gate.active();
        });
        return {is_active, ::testing::internal::GetCapturedStderr()};
    }

  private:
    bool had_prev_ = false;
    std::string prev_;
};

// ── No marker: plain `python atv.py` shape ────────────────────────────────

TEST_F(LauncherGate, ConstructorStaysInactiveAndSilentWithoutMarker)
{
    const auto [active, err] = probe_with_stderr();
    EXPECT_FALSE(active) << "no ATV_LAUNCHER marker must mean inactive";
    EXPECT_TRUE(err.empty()) << "the serial path must be zero-noise, got stderr: " << err;
}

// ── Foreign-PID marker: the inherited-env child-process shape ─────────────
//
// A child python spawned from the launcher-hosted user script inherits
// ATV_LAUNCHER but has a new PID. It must be SILENTLY inactive: no throw, no
// warning (a multiprocessing pool must not print one warning per worker).

TEST_F(LauncherGate, ConstructorStaysInactiveAndSilentForForeignPidMarker)
{
    const std::string foreign = std::to_string(static_cast<long long>(::getpid()) + 1);
    // NOLINTNEXTLINE(concurrency-mt-unsafe): the test has one thread
    ASSERT_EQ(::setenv("ATV_LAUNCHER", foreign.c_str(), 1), 0);

    const auto [active, err] = probe_with_stderr();
    EXPECT_FALSE(active) << "a marker written by another process must not activate the gate";
    EXPECT_TRUE(err.empty()) << "the child-process shape must be silent, got stderr: " << err;
}

TEST_F(LauncherGate, ConstructorRejectsAMarkerThatIsNoProcessId)
{
    for (const char* marker : {"not-a-pid", "", "12x"})
    {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): the test has one thread
        ASSERT_EQ(::setenv("ATV_LAUNCHER", marker, 1), 0);
        EXPECT_THROW(Gate{}, std::invalid_argument) << marker;
    }
}

// Without MPI every rank of the launcher would run the whole task by itself.
TEST_F(LauncherGate, ConstructorRejectsOwnPidMarkerWithoutMpi)
{
    const std::string own = std::to_string(static_cast<long long>(::getpid()));
    // NOLINTNEXTLINE(concurrency-mt-unsafe): the test has one thread
    ASSERT_EQ(::setenv("ATV_LAUNCHER", own.c_str(), 1), 0);
    EXPECT_THROW(Gate{}, std::runtime_error);
}

} // namespace
