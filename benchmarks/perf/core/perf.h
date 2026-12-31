/// @file benchmarks/perf/core/perf.h
/// @brief The atv_perf case API: a static registry of performance cases, the
///        Session a case measures through, and the device hooks it
///        needs (fingerprint, synchronize, profiler window, NVTX ranges).
///
/// A case is one function registered with ATV_PERF_CASE in a source file
/// linked straight into the atv_perf executable:
///
///     ATV_PERF_CASE(s, {"md.residency-cuda", atv_perf::Backend::cuda,
///                       atv_perf::Scope::steady_loop, "steady CUDA MD",
///                       {"lj-nve", "lj-nh"}}) {
///         ... build ...
///         Timer timer(s, sim, frame, steps); // timer.h
///         timer.warmup();
///         timer.measure();
///     }
///
/// A case that is neither a driver nor a component times a callable with
/// Session::warmup and Session::measure. One row of components/catalog.h
/// is enough for a component that a stock driver can host.
///
/// A result holds raw facts only (schema atomiverse.perf-result/2): samples,
/// checks, metrics, device/host/build fingerprints and the attached profile.
/// Statistics and verdicts are made from two results by compare.h.
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "atomiverse/core/precision.h"
#include "atomiverse/core/profile.h"

namespace atv_perf
{

using ATV::BigInt;

/// @brief Backend a case runs on (the device fingerprint is null on cpu).
enum class Backend
{
    cpu,
    cuda
};

/// @brief What one sample covers.
enum class Scope
{
    warm_e2e,    ///< a complete public call on a warm process
    steady_loop, ///< steps of an already built, warmed driver
    kernel,      ///< one kernel or component in isolation
    difference,  ///< a long run minus a short run (setup cancels)
};

/// @brief Static description of a case, shown by `atv_perf list`.
struct CaseInfo
{
    const char* id;                    ///< dotted id, e.g. "md.residency-cuda"
    Backend backend;                   ///< backend of every variant
    Scope scope;                       ///< what one sample covers
    const char* summary;               ///< one line
    std::vector<std::string> variants; ///< first one is the default
    double threshold = 0.03;           ///< material relative change
    double floor_seconds = 1e-5;       ///< noise floor of a sample [s]
};

/// @brief Parsed `atv_perf run` options.
struct Options
{
    std::string case_glob;
    std::optional<std::string> variant;
    std::optional<int> size;
    std::optional<BigInt> steps;
    int repeats = 5;
    int warmup = 1;
    int threads = 0; ///< 0: not pinned (the OMP_NUM_THREADS of the process)
    int device = 0;
    ATV::ProfileLevel timing = ATV::ProfileLevel::off;
    bool profile = false;
    std::string json_path; ///< "" none, "-" stdout
    std::string artifacts_dir;
    /// --param KEY=VALUE case options, in command-line order (keys unique).
    std::vector<std::pair<std::string, std::string>> params;
};

/// @brief Raised by a case for a usage or environment problem (exit 2).
struct UsageError : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

/// @brief One correctness check of a case.
struct Check
{
    std::string name, kind; ///< kind: oracle | cpu_twin | invariant
    double value = 0, reference = 0, bound = 0, atol = 0, rtol = 0;
    std::string unit, provenance; ///< source (oracle) or justification
    bool pass = false;
};

/// @brief One timed sample.
struct Sample
{
    double seconds = 0, units = 0;
    std::string unit;
    /// Wall-clock (Unix epoch) bounds of the timed region, including the
    /// subtracted run of a difference sample: a GPU clock reading counts
    /// only when it was taken while a sample ran.
    double start_unix_s = 0, end_unix_s = 0;
};

/// @brief One series of samples: what runs, and where its time comes from.
struct Measurement
{
    double units = 1;                 ///< units of work in one sample
    std::string_view unit = "call";   ///< name of the unit
    std::function<void()> run;        ///< the sample
    std::function<void()> reset;      ///< untimed, before every sample (may be empty)
    std::function<void()> subtract;   ///< Scope::difference: its wall time is taken off (may be empty)
    std::function<double()> recorded; ///< running total [s] of an engine clock; empty: wall clock
};

/// @brief Clock and throttle state of the GPU while samples ran.
struct GpuReading
{
    double unix_s = 0;
    unsigned sm_mhz = 0;
    unsigned long long event_reasons = 0; ///< NVML clock event bits
};

/// @brief One labelled scalar a case reports (never a statistic).
struct Metric
{
    std::string name;
    double value = 0;
    std::string unit;
};

class Session;
using CaseFn = void (*)(Session&);

/// @brief A registered case.
struct Entry
{
    CaseInfo info;
    CaseFn fn{};
};

/// @brief Every case linked into this executable, in registration order.
std::vector<Entry>& registry();

/// @brief Static registrar behind ATV_PERF_CASE.
struct Registrar
{
    Registrar(CaseInfo info, CaseFn fn);
};

/// @brief Device hooks; CUDA builds link device_cuda.cu, HIP builds
///        device_hip.cu, others device_none.cpp (null fingerprint, no-ops).
namespace device
{
/// @brief JSON object describing visible device 0, or "null".
/// @param index The --device index the process was started for.
/// @param cuda_architectures CMAKE_CUDA_ARCHITECTURES (HIP: CMAKE_HIP_ARCHITECTURES) of the build.
std::string fingerprint_json(int index, std::string_view cuda_architectures);
void synchronize();
void profiler_start();
void profiler_stop();
/// @brief Clock and throttle state now; nothing without a GPU or NVML.
std::optional<GpuReading> gpu_reading();
void range_push(const char* message);
void range_pop();
} // namespace device

/// @brief What a case measures through; one Session per (case, variant).
class Session
{
  public:
    Session(const Entry& entry, const Options& options, std::string variant);

    /// @brief Problem size: --size, else @p dflt (recorded in params).
    int size(int dflt);
    /// @brief Steps (or calls) per sample: --steps, else @p dflt.
    BigInt steps(BigInt dflt);
    /// @brief Samples per measurement (--repeats).
    [[nodiscard]] int repeats() const { return options_.repeats; }
    /// @brief --threads (0 when not pinned).
    [[nodiscard]] int threads() const { return options_.threads; }
    /// @brief The variant this session runs.
    [[nodiscard]] std::string_view variant() const { return variant_; }
    /// @brief Whether --profile asked for a capture window.
    [[nodiscard]] bool profiling() const { return options_.profile; }
    /// @brief The --timing level instrument() applies (off under --profile).
    [[nodiscard]] ATV::ProfileLevel timing() const
    {
        return options_.profile ? ATV::ProfileLevel::off : options_.timing;
    }
    /// @brief Case option --param KEY=VALUE, else @p dflt; the value used is
    ///        recorded in params.options either way.
    std::string param(std::string_view key, std::string_view dflt);
    /// @brief A numeric case option (a malformed value is a UsageError).
    double param_number(std::string_view key, double dflt);
    /// @brief --param keys the case never asked for (an error for the run).
    [[nodiscard]] std::vector<std::string> unused_params() const;

    /// @brief Run @p f --warmup times, untimed.
    template <class F>
    void warmup(F&& f)
    {
        for (int i = 0; i < options_.warmup; ++i)
            f();
    }

    /// @brief Time @p f --repeats times; each sample covers @p units of
    ///        @p unit. The device is synchronized before and after each
    ///        sample (this code runs between runs, never inside one), each
    ///        sample is an NVTX range atv_perf/sample/<k>, and --profile
    ///        brackets the samples with cudaProfilerStart/Stop.
    template <class F>
    void measure(double units, std::string_view unit, F&& f)
    {
        measure({.units = units, .unit = unit, .run = std::ref(f), .reset = {}, .subtract = {}, .recorded = {}});
    }
    /// @brief The general form: see Measurement.
    void measure(const Measurement& m);

    /// @brief Scope::difference: each sample is t(long) - t(short).
    template <class Short, class Long>
    void measure_difference(double units, std::string_view unit, Short&& s, Long&& l)
    {
        measure(
            {.units = units, .unit = unit, .run = std::ref(l), .reset = {}, .subtract = std::ref(s), .recorded = {}});
    }

    /// @brief Compare with a number another program printed (program,
    ///        version and input in @p source).
    void check_oracle(std::string_view name, double value, double reference, double atol, double rtol,
                      std::string_view unit, std::string_view source);
    /// @brief Compare with the same-settings CPU result.
    void check_cpu_twin(std::string_view name, double value, double cpu, double atol, double rtol,
                        std::string_view unit, std::string_view justification);
    /// @brief |value| <= bound (e.g. NVE drift).
    void check_invariant(std::string_view name, double value, double bound, std::string_view unit,
                         std::string_view justification);
    /// @brief A labelled scalar (counts, free-memory snapshots).
    void metric(std::string_view name, double value, std::string_view unit);

    /// @brief What the samples time, for the result: @p type is "driver",
    ///        "component" or (the default) "callable".
    void set_timed(std::string_view type, std::string_view name, std::string_view host);

    /// @brief Apply --timing to @p driver now and again right before the
    ///        first sample, so warm-up launches are not in the profile.
    /// @param at_least Level the measurement itself reads its time from.
    template <class D>
    void instrument(D& driver, ATV::ProfileLevel at_least = ATV::ProfileLevel::off)
    {
        const auto level = std::max(timing(), at_least);
        reset_profile_ = [&driver, level] { driver.enable_profiling(level); };
        reset_profile_();
    }
    /// @brief Embed @p driver's profile (atomiverse.profile/1) in the result
    ///        when --timing asks for one.
    template <class D>
    void attach(const D& driver)
    {
        if (timing() != ATV::ProfileLevel::off)
            profile_json_ = driver.profile().json();
    }

    /// @brief Write an artifact under --artifacts (skipped without it).
    ///        Only rank 0 writes unless @p every_rank (then put the rank in
    ///        @p name).
    void artifact(std::string_view name, const std::function<void(std::ostream&)>& write, bool every_rank = false);

    // ── for main.cpp ─────────────────────────────────────────────────────
    /// @brief The perf-result JSON of this session.
    [[nodiscard]] std::string json(std::string_view status, std::string_view reason) const;
    /// @brief True when every check passed.
    [[nodiscard]] bool checks_pass() const;
    [[nodiscard]] const std::vector<Sample>& samples() const { return samples_; }
    [[nodiscard]] const std::vector<Check>& checks() const { return checks_; }

  private:
    const Entry& entry_;
    const Options& options_;
    std::string variant_;
    std::optional<int> size_;
    std::optional<BigInt> steps_;
    std::vector<std::pair<std::string, std::string>> used_params_;
    std::array<std::string, 3> timed_{"callable", "", ""}; ///< type, name, host
    std::vector<Sample> samples_;
    std::vector<GpuReading> gpu_readings_;
    std::vector<Check> checks_;
    std::vector<Metric> metrics_;
    std::vector<std::pair<std::string, std::string>> artifacts_;
    std::function<void()> reset_profile_;
    std::string profile_json_;
};

/// @brief MPI rank of this process (0 without MPI). atv_perf owns the MPI
///        lifetime in MPI builds; every rank runs the cases, rank 0 reports.
int mpi_rank();
/// @brief Number of MPI ranks (1 without MPI).
int mpi_size();
/// @brief Absolute path of @p relative under the source tree atv_perf was
///        configured from (default case inputs live there).
std::string source_path(std::string_view relative);

/// @brief Glob match with '*' and '?'.
bool glob_match(std::string_view pattern, std::string_view text);
/// @brief Names of the enums, as written to JSON.
const char* to_string(Backend /*b*/);
const char* to_string(Scope /*s*/);

/// @brief A JSON string literal (quoted, escaped).
std::string json_string(std::string_view s);
/// @brief A JSON number; non-finite values become null.
std::string json_number(double v);

} // namespace atv_perf

#define ATV_PERF_CAT2(a, b) a##b
#define ATV_PERF_CAT(a, b) ATV_PERF_CAT2(a, b)
/// @brief Register a case: ATV_PERF_CASE(s, {CaseInfo fields}) { body(s) }.
#define ATV_PERF_CASE(var, ...)                                                                                        \
    static void ATV_PERF_CAT(atv_perf_case_, __LINE__)(::atv_perf::Session&);                                          \
    static const ::atv_perf::Registrar ATV_PERF_CAT(atv_perf_registrar_, __LINE__){                                    \
        ::atv_perf::CaseInfo __VA_ARGS__, &ATV_PERF_CAT(atv_perf_case_, __LINE__)};                                    \
    static void ATV_PERF_CAT(atv_perf_case_, __LINE__)(::atv_perf::Session & var)
