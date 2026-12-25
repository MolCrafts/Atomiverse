/// @file benchmarks/perf/harness/perf.cpp
/// @brief atv_perf registry, Session and the perf-result JSON writer.
#include "perf.h"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

#include "build_info.h"

#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

namespace atv_perf {

std::vector<Entry>& registry() {
    static std::vector<Entry> entries;
    return entries;
}

Registrar::Registrar(CaseInfo info, CaseFn fn) {
    registry().push_back(Entry{std::move(info), fn});
}

bool glob_match(std::string_view p, std::string_view t) {
    std::size_t pi = 0, ti = 0, star = std::string_view::npos, mark = 0;
    while (ti < t.size()) {
        if (pi < p.size() && (p[pi] == '?' || p[pi] == t[ti])) {
            ++pi;
            ++ti;
        } else if (pi < p.size() && p[pi] == '*') {
            star = pi++;
            mark = ti;
        } else if (star != std::string_view::npos) {
            pi = star + 1;
            ti = ++mark;
        } else {
            return false;
        }
    }
    while (pi < p.size() && p[pi] == '*')
        ++pi;
    return pi == p.size();
}

const char* to_string(Backend b) { return b == Backend::cpu ? "cpu" : "cuda"; }

const char* to_string(Scope s) {
    switch (s) {
    case Scope::warm_e2e:
        return "warm_e2e";
    case Scope::steady_loop:
        return "steady_loop";
    case Scope::kernel:
        return "kernel";
    case Scope::difference:
        return "difference";
    }
    return "?";
}

std::string json_string(std::string_view s) {
    std::string out = "\"";
    for (const char c : s) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", c);
                out += buf;
            } else {
                out += c;
            }
        }
    }
    return out + "\"";
}

std::string json_number(double v) {
    if (!std::isfinite(v))
        return "null";
    char buf[32];
    const auto r =
        std::to_chars(buf, buf + sizeof buf, v); // shortest round-trip
    return std::string(buf, r.ptr);
}

std::string host_json(int threads) {
    std::string cpu;
    std::ifstream info("/proc/cpuinfo");
    for (std::string line; std::getline(info, line);)
        if (line.rfind("model name", 0) == 0
            && line.find(':') != std::string::npos) {
            cpu = line.substr(line.find(':') + 2);
            break;
        }
    auto env_int = [](const char* key) -> std::string {
        const char* v = std::getenv(key);
        if (!v || !*v)
            return "null";
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        return *end ? "null" : std::to_string(n);
    };
    std::ostringstream o;
    o << "{\"cpu_model\":" << (cpu.empty() ? "null" : json_string(cpu))
      << ",\"logical_cpus\":" << std::thread::hardware_concurrency()
      << ",\"omp_threads\":" << env_int("OMP_NUM_THREADS")
      << ",\"openblas_threads\":" << env_int("OPENBLAS_NUM_THREADS")
      << ",\"threads_pinned\":" << (threads > 0 ? "true" : "false") << "}";
    return o.str();
}

std::string build_json() {
    namespace b = build_info;
    std::ostringstream o;
    o << "{\"git_sha\":" << (*b::kGitSha ? json_string(b::kGitSha) : "null")
      << ",\"dirty\":"
      << (b::kGitDirtyKnown ? (b::kGitDirty ? "true" : "false") : "null")
      << ",\"build_type\":" << json_string(b::kBuildType)
      << ",\"cuda_architectures\":"
      << (*b::kCudaArchitectures ? json_string(b::kCudaArchitectures) : "null")
      << ",\"cuda_prec_mode\":"
      << (*b::kCudaPrecMode ? json_string(b::kCudaPrecMode) : "null")
      << ",\"real_storage\":" << json_string(b::kRealStorage)
      << ",\"real_work\":" << json_string(b::kRealWork)
      << ",\"id_size\":" << json_string(b::kIdSize)
      << ",\"mpi\":" << (b::kMpi ? "true" : "false") << ",\"domains\":{"
      << b::kDomainsJson << "}"
      << ",\"cxx\":" << json_string(b::kCxx)
      << ",\"nvcc\":" << (*b::kNvcc ? json_string(b::kNvcc) : "null") << "}";
    return o.str();
}

Session::Session(const Entry& entry, const Options& options,
                 std::string variant)
    : entry_(entry), options_(options), variant_(std::move(variant)) {}

int Session::size(int dflt) {
    size_ = options_.size.value_or(dflt);
    return *size_;
}

BigInt Session::steps(BigInt dflt) {
    steps_ = options_.steps.value_or(dflt);
    return *steps_;
}

std::string Session::param(std::string_view key, std::string_view dflt) {
    std::string value(dflt);
    for (const auto& [k, v] : options_.params)
        if (k == key)
            value = v;
    for (auto& [k, v] : used_params_)
        if (k == key) {
            v = value;
            return value;
        }
    used_params_.emplace_back(std::string(key), value);
    return value;
}

double Session::param_number(std::string_view key, double dflt) {
    char buf[32];
    const auto r = std::to_chars(buf, buf + sizeof buf, dflt);
    const std::string text = param(key, std::string_view(buf, r.ptr - buf));
    double value = 0;
    const auto p =
        std::from_chars(text.data(), text.data() + text.size(), value);
    if (p.ec != std::errc{} || p.ptr != text.data() + text.size()
        || !std::isfinite(value))
        throw UsageError("--param " + std::string(key)
                         + " needs a finite number, got '" + text + "'");
    return value;
}

std::vector<std::string> Session::unused_params() const {
    std::vector<std::string> out;
    for (const auto& [k, v] : options_.params) {
        bool used = false;
        for (const auto& u : used_params_)
            used |= u.first == k;
        if (!used)
            out.push_back(k);
    }
    return out;
}

int mpi_rank() {
#ifdef ATV_HAS_MPI
    int initialized = 0, rank = 0;
    MPI_Initialized(&initialized);
    if (initialized)
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    return rank;
#else
    return 0;
#endif
}

int mpi_size() {
#ifdef ATV_HAS_MPI
    int initialized = 0, size = 1;
    MPI_Initialized(&initialized);
    if (initialized)
        MPI_Comm_size(MPI_COMM_WORLD, &size);
    return size;
#else
    return 1;
#endif
}

std::string source_path(std::string_view relative) {
    return (std::filesystem::path(build_info::kSourceDir) / relative).string();
}

namespace {
using Clock = std::chrono::steady_clock;

double seconds_of(const std::function<void()>& f) {
    device::synchronize();
    const auto t0 = Clock::now();
    f();
    device::synchronize();
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

/// Stops the profiler capture window on every exit from a measurement.
struct ProfilerWindow {
    bool open;
    explicit ProfilerWindow(bool on) : open(on) {
        if (open)
            device::profiler_start();
    }
    ~ProfilerWindow() {
        if (open)
            device::profiler_stop();
    }
};
} // namespace

void Session::measure_impl(double units, std::string_view unit,
                           const std::function<void()>& f,
                           const std::function<void()>& subtract) {
    if (!(units > 0))
        throw std::invalid_argument(
            "measure: units per sample must be positive");
    std::vector<std::string> labels;
    labels.reserve(static_cast<std::size_t>(options_.repeats));
    for (int k = 0; k < options_.repeats; ++k)
        labels.push_back("atv_perf/sample/" + std::to_string(k));
    samples_.reserve(samples_.size() + labels.size());
    if (reset_profile_)
        reset_profile_(); // the profile covers the samples, not the warm-up
    ProfilerWindow window(options_.profile);
    const auto unix_now = [] {
        return std::chrono::duration<double>(
                   std::chrono::system_clock::now().time_since_epoch())
            .count();
    };
    for (const auto& label : labels) {
        const double start = unix_now();
        const double base = subtract ? seconds_of(subtract) : 0.0;
        device::synchronize();
        device::range_push(label.c_str());
        const auto t0 = Clock::now();
        f();
        device::synchronize();
        const double t =
            std::chrono::duration<double>(Clock::now() - t0).count();
        device::range_pop();
        samples_.push_back(
            Sample{t - base, units, std::string(unit), start, unix_now()});
    }
}

namespace {
bool within(double v, double ref, double atol, double rtol) {
    return std::isfinite(v) && std::isfinite(ref)
           && std::abs(v - ref) <= atol + rtol * std::abs(ref);
}
} // namespace

void Session::check_oracle(std::string_view name, double value,
                           double reference, double atol, double rtol,
                           std::string_view unit, std::string_view source) {
    checks_.push_back(Check{std::string(name), "oracle", value, reference, 0.0,
                            atol, rtol, std::string(unit), std::string(source),
                            within(value, reference, atol, rtol)});
}

void Session::check_cpu_twin(std::string_view name, double value, double cpu,
                             double atol, double rtol, std::string_view unit,
                             std::string_view justification) {
    checks_.push_back(Check{std::string(name), "cpu_twin", value, cpu, 0.0,
                            atol, rtol, std::string(unit),
                            std::string(justification),
                            within(value, cpu, atol, rtol)});
}

void Session::check_invariant(std::string_view name, double value, double bound,
                              std::string_view unit,
                              std::string_view justification) {
    checks_.push_back(Check{std::string(name), "invariant", value, 0.0, bound,
                            0.0, 0.0, std::string(unit),
                            std::string(justification),
                            std::isfinite(value) && std::abs(value) <= bound});
}

void Session::metric(std::string_view name, double value,
                     std::string_view unit) {
    metrics_.push_back(Metric{std::string(name), value, std::string(unit)});
}

void Session::artifact(std::string_view name,
                       const std::function<void(std::ostream&)>& write,
                       bool every_rank) {
    if (options_.artifacts_dir.empty() || (!every_rank && mpi_rank() != 0))
        return;
    const std::string file =
        std::string(entry_.info.id) + "--" + variant_ + "." + std::string(name);
    const auto path = std::filesystem::path(options_.artifacts_dir) / file;
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    write(out);
    artifacts_.emplace_back(std::string(name), file);
}

bool Session::checks_pass() const {
    for (const auto& c : checks_)
        if (!c.pass)
            return false;
    return true;
}

std::string Session::json(std::string_view status,
                          std::string_view reason) const {
    const auto& info = entry_.info;
    auto opt = [](const auto& v) {
        return v ? std::to_string(*v) : std::string("null");
    };
    std::ostringstream o;
    o << "{\"schema\":\"atomiverse.perf-result/1\",\"case\":{\"id\":"
      << json_string(info.id) << ",\"variant\":" << json_string(variant_)
      << ",\"backend\":" << json_string(to_string(info.backend))
      << ",\"scope\":" << json_string(to_string(info.scope))
      << ",\"summary\":" << json_string(info.summary)
      << ",\"params\":{\"size\":" << opt(size_) << ",\"steps\":" << opt(steps_)
      << ",\"warmup\":" << options_.warmup
      << ",\"repeats\":" << options_.repeats
      << ",\"threads\":" << options_.threads << ",\"options\":{";
    for (std::size_t i = 0; i < used_params_.size(); ++i)
        o << (i ? "," : "") << json_string(used_params_[i].first) << ":"
          << json_string(used_params_[i].second);
    o << "}}"
      << ",\"threshold\":" << json_number(info.threshold)
      << ",\"floor_seconds\":" << json_number(info.floor_seconds) << "}"
      << ",\"status\":" << json_string(status)
      << ",\"reason\":" << (reason.empty() ? "null" : json_string(reason))
      << ",\"timing\":"
      << json_string(ATV::level_name(options_.profile ? ATV::ProfileLevel::off
                                                      : options_.timing))
      << ",\"profiled\":" << (options_.profile ? "true" : "false")
      << ",\"samples\":[";
    for (std::size_t i = 0; i < samples_.size(); ++i)
        o << (i ? "," : "")
          << "{\"seconds\":" << json_number(samples_[i].seconds)
          << ",\"units\":" << json_number(samples_[i].units)
          << ",\"unit\":" << json_string(samples_[i].unit)
          << ",\"start_unix_s\":" << json_number(samples_[i].start_unix_s)
          << ",\"end_unix_s\":" << json_number(samples_[i].end_unix_s) << "}";
    o << "],\"checks\":[";
    for (std::size_t i = 0; i < checks_.size(); ++i) {
        const auto& c = checks_[i];
        o << (i ? "," : "") << "{\"name\":" << json_string(c.name)
          << ",\"kind\":" << json_string(c.kind)
          << ",\"value\":" << json_number(c.value);
        if (c.kind == "invariant")
            o << ",\"bound\":" << json_number(c.bound);
        else
            o << ",\"reference\":" << json_number(c.reference)
              << ",\"atol\":" << json_number(c.atol)
              << ",\"rtol\":" << json_number(c.rtol);
        o << ",\"unit\":" << json_string(c.unit)
          << ",\"pass\":" << (c.pass ? "true" : "false") << ","
          << (c.kind == "oracle" ? "\"source\":" : "\"justification\":")
          << json_string(c.provenance) << "}";
    }
    o << "],\"metrics\":{";
    for (std::size_t i = 0; i < metrics_.size(); ++i)
        o << (i ? "," : "") << json_string(metrics_[i].name)
          << ":{\"value\":" << json_number(metrics_[i].value)
          << ",\"unit\":" << json_string(metrics_[i].unit) << "}";
    o << "},\"device\":"
      << (info.backend == Backend::cuda
              ? device::fingerprint_json(options_.device,
                                         build_info::kCudaArchitectures)
              : std::string("null"))
      << ",\"host\":" << host_json(options_.threads)
      << ",\"build\":" << build_json()
      << ",\"profile\":" << (profile_json_.empty() ? "null" : profile_json_)
      << ",\"artifacts\":{";
    for (std::size_t i = 0; i < artifacts_.size(); ++i)
        o << (i ? "," : "") << json_string(artifacts_[i].first) << ":"
          << json_string(artifacts_[i].second);
    o << "}}";
    return o.str();
}

} // namespace atv_perf
