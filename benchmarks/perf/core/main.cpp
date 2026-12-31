/// @file benchmarks/perf/core/main.cpp
/// @brief The atv_perf command line.
///
///   atv_perf list [--json]
///   atv_perf run --case GLOB [--variant V] [--size N] [--steps N]
///                [--repeats 5] [--warmup 1] [--threads N] [--device K]
///                [--timing off|components|scopes|trace] [--profile]
///                [--json OUT|-] [--artifacts DIR] [--param KEY=VALUE]...
///   atv_perf compare --before FILE... --after FILE...
///   atv_perf ab --before BINARY [--rounds 2] RUN-OPTIONS
///
/// `ab` runs another build of atv_perf and this one in turn (before, after,
/// after, before) with the same run options, then compares the pooled samples.
///
/// MPI builds: atv_perf owns the MPI lifetime; every rank runs the selected
/// cases (launch under mpiexec for multi-rank points) and rank 0 reports.
///
/// Exit codes: 0 every selected case ran and passed its checks; 1 a check
/// failed (status wrong_answer) or a comparison found a regression; 2 usage or
/// runtime error.
#include "atomiverse/core/internal/environment.h"
#include <spawn.h>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "atomiverse/core/log.h"
#include "compare.h"
#include "perf.h"

#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

// POSIX defines it and leaves its declaration to the program; glibc has one, macOS has none.
extern "C" char** environ; // NOLINT(readability-redundant-declaration)

namespace
{
using namespace atv_perf;

constexpr const char* kUsage = "usage: atv_perf list [--json]\n"
                               "       atv_perf run --case GLOB [--variant V] [--size N] [--steps N]\n"
                               "                    [--repeats N=5] [--warmup N=1] [--threads N] "
                               "[--device K]\n"
                               "                    [--timing off|components|scopes|trace] [--profile]\n"
                               "                    [--json OUT|-] [--artifacts DIR] "
                               "[--param KEY=VALUE]...\n"
                               "       atv_perf compare --before FILE... --after FILE...\n"
                               "       atv_perf ab --before BINARY [--rounds N=2] RUN-OPTIONS\n"
                               "exit: 0 ok, 1 a check failed or a case regressed, 2 usage or runtime error\n";

template <class T>
T parse_int(const std::string& flag, const std::string& text, T lo)
{
    T value{};
    const auto* end = text.data() + text.size();
    const auto r = std::from_chars(text.data(), end, value);
    if (r.ec != std::errc{} || r.ptr != end || value < lo)
        throw UsageError(flag + " needs an integer >= " + std::to_string(lo) + ", got '" + text + "'");
    return value;
}

int list(bool json)
{
    if (json)
    {
        std::cout << "[";
        for (std::size_t i = 0; i < registry().size(); ++i)
        {
            const auto& c = registry()[i].info;
            std::cout << (i ? "," : "") << "{\"id\":" << json_string(c.id)
                      << ",\"backend\":" << json_string(to_string(c.backend))
                      << ",\"scope\":" << json_string(to_string(c.scope)) << ",\"summary\":" << json_string(c.summary)
                      << ",\"variants\":[";
            for (std::size_t v = 0; v < c.variants.size(); ++v)
                std::cout << (v ? "," : "") << json_string(c.variants[v]);
            std::cout << "],\"threshold\":" << json_number(c.threshold)
                      << ",\"floor_seconds\":" << json_number(c.floor_seconds) << "}";
        }
        std::cout << "]\n";
        return 0;
    }
    for (const auto& e : registry())
    {
        std::cout << e.info.id << "  [" << to_string(e.info.backend) << ", " << to_string(e.info.scope) << "]  "
                  << e.info.summary << "\n";
        if (!e.info.variants.empty())
        {
            std::cout << "    variants:";
            for (const auto& v : e.info.variants)
                std::cout << ' ' << v;
            std::cout << "\n";
        }
    }
    return 0;
}

Options parse_run(int argc, char** argv)
{
    Options o;
    for (int a = 2; a < argc; ++a)
    {
        const std::string arg = argv[a];
        auto value = [&]() -> std::string {
            if (a + 1 >= argc)
                throw UsageError(arg + " needs a value");
            return argv[++a];
        };
        if (arg == "--case")
        {
            o.case_glob = value();
        }
        else if (arg == "--variant")
        {
            o.variant = value();
        }
        else if (arg == "--size")
        {
            o.size = parse_int<int>(arg, value(), 1);
        }
        else if (arg == "--steps")
        {
            o.steps = parse_int<BigInt>(arg, value(), 1);
        }
        else if (arg == "--repeats")
        {
            o.repeats = parse_int<int>(arg, value(), 1);
        }
        else if (arg == "--warmup")
        {
            o.warmup = parse_int<int>(arg, value(), 0);
        }
        else if (arg == "--threads")
        {
            o.threads = parse_int<int>(arg, value(), 1);
        }
        else if (arg == "--device")
        {
            o.device = parse_int<int>(arg, value(), 0);
        }
        else if (arg == "--timing")
        {
            try
            {
                o.timing = ATV::parse_profile_level(value());
            }
            catch (const std::exception& e)
            {
                throw UsageError(std::string("--timing: ") + e.what());
            }
        }
        else if (arg == "--profile")
        {
            o.profile = true;
        }
        else if (arg == "--json")
        {
            o.json_path = value();
        }
        else if (arg == "--artifacts")
        {
            o.artifacts_dir = value();
        }
        else if (arg == "--param")
        {
            const std::string kv = value();
            const auto eq = kv.find('=');
            if (eq == 0 || eq == std::string::npos)
                throw UsageError("--param needs KEY=VALUE, got '" + kv + "'");
            const std::string key = kv.substr(0, eq);
            for (const auto& p : o.params)
            {
                if (p.first == key)
                    throw UsageError("--param " + key + " given twice");
            }
            o.params.emplace_back(key, kv.substr(eq + 1));
        }
        else
        {
            throw UsageError("unknown argument " + arg);
        }
    }
    if (o.case_glob.empty())
        throw UsageError("run needs --case GLOB");
    if (o.profile && o.timing != ATV::ProfileLevel::off)
    {
        throw UsageError("--profile records a capture window with --timing off; "
                         "profile and time in separate runs");
    }
    return o;
}

/// --threads and --device are process environment (OpenMP/OpenBLAS read
/// their thread counts at load, CUDA its visible devices at init), so the
/// program sets them and re-executes itself once before anything runs.
void apply_environment(const Options& o, char** argv, bool device_given)
{
    std::vector<std::pair<std::string, std::string>> want;
    if (o.threads > 0)
    {
        want.emplace_back("OMP_NUM_THREADS", std::to_string(o.threads));
        want.emplace_back("OPENBLAS_NUM_THREADS", std::to_string(o.threads));
    }
    const char* reexec = ATV::detail::environment("ATV_PERF_REEXEC");
    if (device_given && !reexec)
    {
        std::string visible = std::to_string(o.device);
        if (const char* cvd = ATV::detail::environment("CUDA_VISIBLE_DEVICES"); cvd && *cvd)
        {
            std::vector<std::string> ids;
            std::stringstream ss(cvd);
            for (std::string id; std::getline(ss, id, ',');)
                ids.push_back(id);
            if (o.device >= static_cast<int>(ids.size()))
                throw UsageError("--device " + std::to_string(o.device) + " is not in CUDA_VISIBLE_DEVICES=" + cvd);
            visible = ids[static_cast<std::size_t>(o.device)];
        }
        want.emplace_back("CUDA_VISIBLE_DEVICES", visible);
    }
    bool differs = false;
    for (const auto& [k, v] : want)
    {
        const char* cur = ATV::detail::environment(k.c_str());
        differs |= (cur == nullptr) || v != cur;
    }
    if (!differs)
        return;
    if (reexec)
        throw UsageError("environment still differs after re-exec");
    for (const auto& [k, v] : want)
        setenv(k.c_str(), v.c_str(), 1); // NOLINT(concurrency-mt-unsafe): no thread runs yet
    setenv("ATV_PERF_REEXEC", "1", 1);   // NOLINT(concurrency-mt-unsafe): no thread runs yet
    // NOLINTNEXTLINE(clang-analyzer-optin.taint.GenericTaint): the program starts itself with its own arguments
    execv("/proc/self/exe", argv);
    throw std::system_error(errno, std::generic_category(), "re-exec failed");
}

struct Job
{
    const Entry* entry;
    std::string variant;
};

/// The registered cases that the command line selects.
std::vector<Job> select_jobs(const Options& o)
{
    std::vector<Job> jobs;
    bool matched = false;
    for (const auto& e : registry())
    {
        if (!glob_match(o.case_glob, e.info.id))
            continue;
        matched = true;
        const auto& vs = e.info.variants;
        if (!o.variant)
        {
            jobs.push_back({&e, vs.empty() ? std::string() : vs.front()});
        }
        else if (std::ranges::find(vs, *o.variant) != vs.end())
        {
            jobs.push_back({&e, *o.variant});
        }
    }
    if (!matched)
        throw UsageError("no case matches '" + o.case_glob + "' (see: atv_perf list)");
    if (jobs.empty())
        throw UsageError(std::format("no case matching '{}' has variant '{}'", o.case_glob, o.variant.value_or("")));
    return jobs;
}

struct Outcome
{
    std::string status = "ok";
    std::string reason;
    [[nodiscard]] int exit_code() const { return status == "ok" ? 0 : status == "wrong_answer" ? 1 : 2; }
};

/// Run the case and judge what it recorded.
Outcome run_case(const Job& job, Session& s)
{
    try
    {
        job.entry->fn(s);
    }
    catch (const std::exception& e)
    {
        return {"error", e.what()};
    }
    std::string unused;
    for (const auto& k : s.unused_params())
        unused += (unused.empty() ? "" : ", ") + k;
    if (!unused.empty())
        return {"error", "unknown --param for this case: " + unused};
    if (s.samples().empty())
        return {"error", "the case recorded no samples"};
    if (s.checks_pass())
        return {};
    std::string failed;
    for (const auto& c : s.checks())
    {
        if (!c.pass)
            failed += (failed.empty() ? "" : "; ") + c.name;
    }
    return {"wrong_answer", "check failed: " + failed};
}

/// One line for the person who started the program.
void print_line(std::ostream& human, const Job& job, const Session& s, const Outcome& verdict)
{
    human << job.entry->info.id << " [" << job.variant << "] " << verdict.status;
    if (!s.samples().empty())
    {
        std::vector<double> per;
        for (const auto& smp : s.samples())
            per.push_back(smp.seconds / smp.units);
        human << "  median " << median(per) * 1e6 << " us/" << s.samples().front().unit << " (n=" << per.size() << ")";
    }
    human << "  checks " << std::ranges::count_if(s.checks(), [](const auto& c) { return c.pass; }) << "/"
          << s.checks().size();
    if (!verdict.reason.empty())
        human << "  -- " << verdict.reason;
    human << "\n";
}

void write_report(const std::string& json_path, const std::vector<std::string>& results)
{
    std::string doc = "[";
    for (std::size_t i = 0; i < results.size(); ++i)
        doc += (i ? ",\n" : "\n") + results[i];
    doc += "\n]\n";
    if (json_path == "-")
    {
        std::cout << doc;
    }
    else if (!json_path.empty())
    {
        std::ofstream out(json_path);
        if (!out)
            throw std::runtime_error("cannot write " + json_path);
        out << doc;
    }
}

int run(int argc, char** argv)
{
    const Options o = parse_run(argc, argv);
    bool device_given = false;
    for (int a = 2; a < argc; ++a)
        device_given |= std::strcmp(argv[a], "--device") == 0;
    apply_environment(o, argv, device_given);
#ifdef ATV_HAS_MPI
    // The library never initializes MPI; the executable owns its lifetime,
    // started after the environment re-exec above.
    struct MpiLifetime
    {
        MpiLifetime()
        {
            int provided = 0;
            MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided);
            if (provided < MPI_THREAD_FUNNELED)
                MPI_Abort(MPI_COMM_WORLD, 2);
        }
        ~MpiLifetime() { MPI_Finalize(); }
    } mpi_lifetime;
#endif
    // Errors only: the CUDA runtime's lazy-loading notices would bury the
    // report. ATV_LOG_LEVEL overrides.
    ATV::log_init({.level = spdlog::level::err});

    const bool root = mpi_rank() == 0;
    std::ostream& human = o.json_path == "-" ? std::cerr : std::cout;
    std::vector<std::string> results;
    int code = 0;
    for (const auto& job : select_jobs(o))
    {
        if (o.timing == ATV::ProfileLevel::off)
            ATV::report_logger().set_level(spdlog::level::off); // no end-of-run tables between the results
        Session s(*job.entry, o, job.variant);
        const Outcome verdict = run_case(job, s);
        code = std::max(code, verdict.exit_code());
        results.push_back(s.json(verdict.status, verdict.reason));
        if (root)
            print_line(human, job, s, verdict);
    }
    if (root)
        write_report(o.json_path, results);
    return code;
}

std::string read_file(const std::filesystem::path& path)
{
    std::ifstream in(path);
    if (!in)
        throw UsageError("cannot read " + path.string());
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

int report(const std::vector<Comparison>& rows)
{
    std::cout << table(rows);
    return std::ranges::any_of(rows, [](const auto& r) { return r.verdict == Verdict::regressed; }) ? 1 : 0;
}

int compare_files(int argc, char** argv)
{
    std::vector<std::string> sides[2];
    std::vector<std::string>* side = nullptr;
    for (int a = 2; a < argc; ++a)
    {
        const std::string arg = argv[a];
        if (arg == "--before" || arg == "--after")
        {
            side = &sides[arg == "--after" ? 1 : 0];
        }
        else if (side == nullptr)
        {
            throw UsageError("unknown argument " + arg);
        }
        else
        {
            side->push_back(read_file(arg));
        }
    }
    if (sides[0].empty() || sides[1].empty())
        throw UsageError("compare needs --before FILE... and --after FILE...");
    return report(compare(sides[0], sides[1]));
}

/// Run @p binary with @p args and return the results it wrote.
std::string run_binary(const std::string& binary, std::vector<std::string> args, const std::filesystem::path& out)
{
    args.insert(args.begin(), {binary, "run"});
    args.insert(args.end(), {"--json", out.string()});
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (auto& a : args)
        argv.push_back(a.data());
    argv.push_back(nullptr);
    pid_t child = 0;
    if (const int error = posix_spawn(&child, binary.c_str(), nullptr, nullptr, argv.data(), environ); error != 0)
        throw std::system_error(error, std::generic_category(), "cannot start " + binary);
    int status = 0;
    while (waitpid(child, &status, 0) < 0)
    {
        if (errno != EINTR)
            throw std::system_error(errno, std::generic_category(), "waitpid");
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) > 1)
        throw std::runtime_error(binary + " failed");
    return read_file(out);
}

int interleave(int argc, char** argv)
{
    std::string before;
    int rounds = 2;
    std::vector<std::string> args;
    for (int a = 2; a < argc; ++a)
    {
        const std::string arg = argv[a];
        if (arg == "--json")
            throw UsageError("ab writes a table, not --json");
        if (arg != "--before" && arg != "--rounds")
        {
            args.push_back(arg);
            continue;
        }
        if (a + 1 >= argc)
            throw UsageError(arg + " needs a value");
        const std::string value = argv[++a];
        if (arg == "--before")
        {
            before = std::filesystem::absolute(value).string();
        }
        else
        {
            rounds = parse_int<int>(arg, value, 1);
        }
    }
    if (before.empty())
        throw UsageError("ab needs --before BINARY");
    const std::string binaries[2] = {before, std::filesystem::read_symlink("/proc/self/exe").string()};
    std::string pattern = (std::filesystem::temp_directory_path() / "atv_perf.XXXXXX").string();
    if (mkdtemp(pattern.data()) == nullptr)
        throw std::system_error(errno, std::generic_category(), "mkdtemp");
    const std::filesystem::path dir = pattern;
    std::vector<std::string> sides[2];
    for (int turn = 0; turn < 2 * rounds; ++turn)
    {
        const int side = (turn % 4 == 1 || turn % 4 == 2) ? 1 : 0;
        std::cout << (side == 1 ? "after:  " : "before: ") << std::flush;
        sides[side].push_back(run_binary(binaries[side], args, dir / (std::to_string(turn) + ".json")));
    }
    std::filesystem::remove_all(dir);
    return report(compare(sides[0], sides[1]));
}
} // namespace

int main(int argc, char** argv)
{
    try
    {
        std::vector<std::string> ids;
        for (const auto& e : registry())
        {
            for (const auto& id : ids)
            {
                if (id == e.info.id)
                    throw std::logic_error(std::string("duplicate case id ") + id);
            }
            ids.emplace_back(e.info.id);
        }
        const std::string cmd = argc > 1 ? argv[1] : "";
        if (cmd == "list")
        {
            if (argc > 3 || (argc == 3 && std::strcmp(argv[2], "--json") != 0))
                throw UsageError("list takes only --json");
            return list(argc == 3);
        }
        if (cmd == "run")
            return run(argc, argv);
        if (cmd == "compare")
            return compare_files(argc, argv);
        if (cmd == "ab")
            return interleave(argc, argv);
        if (cmd == "-h" || cmd == "--help")
        {
            std::cout << kUsage;
            return 0;
        }
        throw UsageError(cmd.empty() ? "give a command" : "unknown command " + cmd);
    }
    catch (const UsageError& e)
    {
        std::cerr << "atv_perf: " << e.what() << "\n" << kUsage;
        return 2;
    }
    catch (const std::exception& e)
    {
        std::cerr << "atv_perf: " << e.what() << "\n";
        return 2;
    }
}
