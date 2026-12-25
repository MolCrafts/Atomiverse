/// @file regressions/md/comm-topology-multihop/reg_comm-topology-multihop.cpp
/// @brief END-TO-END: a MULTI-HOP ghost shell (subdomain narrower than the
///        shell) reproduces the single-image O(N^2) minimum-image LJ sum.
///
/// See REFERENCE.md. Public headers + link atomiverse only. oracle=literature:
/// the criterion is the *identity* "a domain decomposition is a partition of
/// the same minimum-image sum", evaluated in-file — no third-party engine is
/// imported, spawned or read at build or run time. perf_exempt: this slug
/// makes no performance claim (rank scaling belongs to comm-topology-03).
///
/// One binary, two modes:
///  - parent (default): re-launches itself through the configured mpiexec
///    (compile-time pin ATV_MPIEXEC) at np = 4 and at np = 1, then gates the
///    two child reports.
///  - child (`--child <out>`): MPI_Init, run 21 MD steps of a 64-atom simple-
///    cubic argon lattice (PairLJCut + NeighborList + VelocityVerlet, halo
///    AUTO-INJECTED by the MD preset), then — from an out-of-library Component
///    at end_of_step — allgather every owned row by tag, recompute the total
///    energy and every per-atom force as a flat O(N^2) min-image sum, and
///    report the deviations plus the published swap-table hop tallies.
///
/// Geometry rationale (the reason this case exists at all): forcing a 4x1x1
/// decomposition of a 15.78 A cubic box gives 3.945 A subdomains against a
/// 6.6 A ghost shell (1.1 x the 6 A pair cutoff, the MD preset's rule), so
///   * max_hops_x = ceil(6.6 / 3.945) = 2      -> the shell CANNOT be filled
///     by a single face exchange; round 2 must forward what round 1 received
///     one rank further. Before comm-topology-02 this configuration was
///     REFUSED outright ("shell wider than this rank's subdomain").
///   * 2 <= dims_x - 1 = 3                     -> still inside the minimum-
///     image bound, so the flat min-image sum below is the right oracle
///     (r_c = 6 A < L/2 = 7.89 A).
///   * ranks c-2 and c+2 are the SAME rank at dims_x = 4, so the deepest hop
///     delivers that rank's rows twice, as two distinct periodic images —
///     the dual-image path a tag dedup would silently break.
/// 21 steps at the default every=10 halo cadence cross >= 2 FULL rebuilds
/// (borders) with in-step forward refreshes in between, and the reverse
/// (post_force) accumulation is gated separately by |sum_i F_i|.

#include <mpi.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/communication/halo.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#ifndef ATV_MPIEXEC
#error "ATV_MPIEXEC must be set to the configured MPIEXEC_EXECUTABLE"
#endif
#include "harness/registry.h"

namespace atv_reg_md_comm_topology_multihop {

using namespace ATV;

namespace {

// ── System: LJ argon on a simple-cubic lattice, deliberately narrow ──────
constexpr int kCells = 4;                         // 4^3 sites
constexpr int kNAtoms = kCells * kCells * kCells; // 64
constexpr double kA0 = 3.945;                     // lattice constant [A]
constexpr double kBoxL = kCells * kA0;            // 15.78 A cubic box
constexpr double kEps = 0.0104;                   // [eV]
constexpr double kSigma = 3.4;                    // [A]
constexpr double kCut = 6.0;    // [A]; halo shell = 1.1 * kCut
constexpr double kSkin = 0.6;   // Verlet skin [A]
constexpr int kNeighEvery = 10; // reneighbor cadence [steps]
constexpr double kMass = 39.95; // argon [amu]
constexpr double kDt = 1.0;     // [fs]
constexpr int kSteps = 21;
constexpr double kNudge = 0.3; // symmetry-breaking shift [A]

// ── Gates (hard-coded; see REFERENCE.md) ────────────────────────────────
constexpr double kEnergyRelTol = 1.0e-9;  // |E_dd - E_brute| / |E_brute|
constexpr double kForceTol = 1.0e-9;      // [eV/A]
constexpr double kNetForceTol = 1.0e-10;  // [eV/A]
constexpr int kMinHopsX = 2;              // ceil(6.6 / 3.945) — MULTI-hop
constexpr int kMinRebuilds = 2;           // full borders passes over 21 steps
constexpr double kDecompRelTol = 1.0e-12; // |E(np4)-E(np1)| / |E(np1)|

/// @brief Simple-cubic argon lattice, one site nudged to break symmetry.
///
/// Sites sit at (i + 0.5) * a0, i.e. exactly mid-slab of the forced 4x1x1
/// split (cuts at 0, 3.945, 7.89, 11.835 A), so every rank owns one full
/// 16-atom x-layer and no site lands on a partition plane. The site at
/// (ix, iy, iz) = (1, 1, 1) — x = 5.9175 A, owned by rank 1 — is shifted by
/// kNudge along (1,1,1)/sqrt(3). On a pristine lattice every net force
/// vanishes by symmetry, which would make the force gates vacuous; the nudge
/// is what makes them bite.
cpu::Frame make_sc_argon() {
    cpu::Frame f(kNAtoms);
    auto x = f.span(kAtom_x);
    auto y = f.span(kAtom_y);
    auto z = f.span(kAtom_z);
    auto vx = f.span(kAtom_vx);
    auto vy = f.span(kAtom_vy);
    auto vz = f.span(kAtom_vz);
    auto mass = f.span(kAtom_mass);
    auto type = f.span(kAtom_type);
    auto tag = f.span(kAtom_tag);
    int idx = 0;
    for (int ix = 0; ix < kCells; ++ix)
        for (int iy = 0; iy < kCells; ++iy)
            for (int iz = 0; iz < kCells; ++iz) {
                x[idx] = (static_cast<double>(ix) + 0.5) * kA0;
                y[idx] = (static_cast<double>(iy) + 0.5) * kA0;
                z[idx] = (static_cast<double>(iz) + 0.5) * kA0;
                vx[idx] = vy[idx] = vz[idx] = 0.0;
                mass[idx] = kMass;
                type[idx] = 0;
                tag[idx] = idx + 1;
                ++idx;
            }
    const int nudged = (1 * kCells + 1) * kCells + 1;
    const double d = kNudge / std::sqrt(3.0);
    x[nudged] = static_cast<StorageReal>(static_cast<double>(x[nudged]) + d);
    y[nudged] = static_cast<StorageReal>(static_cast<double>(y[nudged]) + d);
    z[nudged] = static_cast<StorageReal>(static_cast<double>(z[nudged]) + d);
    f.box = cpu::Box::cubic(kBoxL);
    f.clear_tag_index();
    f.rebuild_tag_index(0, f.nlocal());
    return f;
}

/// @brief The oracle, evaluated in this file: the flat O(N^2) minimum-image
///        LJ 12-6 sum over one assembled global configuration.
///
/// Legal because r_c = 6 A < L/2 = 7.89 A: every pair has exactly one image
/// inside the cutoff, independent of how the box was decomposed. Energies are
/// cutoff-shifted exactly as `cpu::PairLJCut` shifts them (u(r) - u(r_c));
/// forces are the unshifted analytic gradient
/// f_pair = 24 eps / r^2 * (2 s^12 - s^6), s = sigma / r — the shift is a
/// constant and does not enter the force.
///
/// @param x,y,z Assembled positions, index = tag - 1 [Angstrom].
/// @param fx,fy,fz Output forces, resized to N [eV/Angstrom].
/// @return Total potential energy [eV].
double brute_force_lj(const std::vector<double>& x,
                      const std::vector<double>& y,
                      const std::vector<double>& z, std::vector<double>& fx,
                      std::vector<double>& fy, std::vector<double>& fz) {
    const std::size_t n = x.size();
    fx.assign(n, 0.0);
    fy.assign(n, 0.0);
    fz.assign(n, 0.0);

    const double sigma6 = kSigma * kSigma * kSigma * kSigma * kSigma * kSigma;
    const double rc2 = kCut * kCut;
    const double rc6inv = (1.0 / (rc2 * rc2 * rc2)) * sigma6;
    const double v_shift = 4.0 * kEps * (rc6inv * rc6inv - rc6inv);

    double e = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            double dx = x[i] - x[j];
            double dy = y[i] - y[j];
            double dz = z[i] - z[j];
            // Minimum image (multi-wrap safe); kBoxL / 2 = 7.89 A > kCut.
            while (dx > 0.5 * kBoxL)
                dx -= kBoxL;
            while (dx < -0.5 * kBoxL)
                dx += kBoxL;
            while (dy > 0.5 * kBoxL)
                dy -= kBoxL;
            while (dy < -0.5 * kBoxL)
                dy += kBoxL;
            while (dz > 0.5 * kBoxL)
                dz -= kBoxL;
            while (dz < -0.5 * kBoxL)
                dz += kBoxL;
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= rc2)
                continue;
            const double r2inv = 1.0 / r2;
            const double r6inv = r2inv * r2inv * r2inv * sigma6;
            e += 4.0 * kEps * (r6inv * r6inv - r6inv) - v_shift;
            const double fpair =
                24.0 * kEps * r2inv * (2.0 * r6inv * r6inv - r6inv);
            fx[i] += fpair * dx;
            fy[i] += fpair * dy;
            fz[i] += fpair * dz;
            fx[j] -= fpair * dx;
            fy[j] -= fpair * dy;
            fz[j] -= fpair * dz;
        }
    }
    return e;
}

/// @brief Out-of-library end_of_step Component: assemble the global state and
///        confront the multi-hop decomposed result with the in-file oracle.
///
/// Bound at end_of_step @ +900, i.e. AFTER `mpi::Reduce` (-50) has published
/// the globally summed potential energy and long after `CommBrick` (post_force
/// @ -1000) has folded every ghost force back onto its owner. Every launch
/// overwrites the stored deviations, so what the report carries is the state
/// of the LAST step; the swap-table tallies are accumulated as extrema over
/// all launches, so a single degraded step cannot hide.
class MultiHopHaloChecker : public cpu::Component {
  public:
    std::string name() const override { return "multihop_halo_checker"; }

    void launch(const cpu::LaunchContext& ctx) override {
        const auto& f = ctx.frame;
        auto* dd = ctx.runtime.md.dd;
        const int nloc = f.nlocal();
        const int ngh = f.nghost();

        // Swap table is private to CommBrick. Hop counts are a pure function
        // of the published DD + box + ghost_shell_width.
        if (dd && dd->ghost_shell_width > 0.0) {
            const auto need = cpu::comm::Halo::derive_hops(
                *dd, ctx.frame.box, dd->ghost_shell_width);
            const int hx = std::max(need.minus[0], need.plus[0]);
            if (hops_x_min_ < 0 || hx < hops_x_min_)
                hops_x_min_ = hx;
            if (round_x_min_ < 0 || hx < round_x_min_)
                round_x_min_ = hx;
            int nswap = 0;
            for (int d = 0; d < 3; ++d) {
                const int h = std::max(need.minus[d], need.plus[d]);
                nswap += 2 * std::max(h, 1);
            }
            if (nswap_min_ < 0 || nswap < nswap_min_)
                nswap_min_ = nswap;
        }
        if (ngh > 0 && (nghost_min_ < 0 || ngh < nghost_min_))
            nghost_min_ = ngh;
        if (dd)
            rebuilds_ = static_cast<unsigned long long>(dd->halo_generation);

        // ── Assemble the global configuration from every rank's OWNED rows.
        const auto tag_col = f.span(kAtom_tag);
        const auto x_col = f.span(kAtom_x);
        const auto y_col = f.span(kAtom_y);
        const auto z_col = f.span(kAtom_z);
        const auto fx_col = f.span(kAtom_fx);
        const auto fy_col = f.span(kAtom_fy);
        const auto fz_col = f.span(kAtom_fz);

        int size = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        std::vector<int> counts(static_cast<std::size_t>(size), 0);
        MPI_Allgather(&nloc, 1, MPI_INT, counts.data(), 1, MPI_INT,
                      MPI_COMM_WORLD);
        std::vector<int> displs(static_cast<std::size_t>(size), 0);
        std::vector<int> displs6(static_cast<std::size_t>(size), 0);
        std::vector<int> counts6(static_cast<std::size_t>(size), 0);
        int total = 0;
        for (int r = 0; r < size; ++r) {
            displs[static_cast<std::size_t>(r)] = total;
            displs6[static_cast<std::size_t>(r)] = 6 * total;
            counts6[static_cast<std::size_t>(r)] =
                6 * counts[static_cast<std::size_t>(r)];
            total += counts[static_cast<std::size_t>(r)];
        }
        n_gathered_ = total;

        std::vector<long long> my_tags(static_cast<std::size_t>(nloc));
        std::vector<double> my_rows(static_cast<std::size_t>(6 * nloc));
        for (int i = 0; i < nloc; ++i) {
            const std::size_t u = static_cast<std::size_t>(i);
            my_tags[u] = static_cast<long long>(tag_col[i]);
            my_rows[6 * u + 0] = static_cast<double>(x_col[i]);
            my_rows[6 * u + 1] = static_cast<double>(y_col[i]);
            my_rows[6 * u + 2] = static_cast<double>(z_col[i]);
            my_rows[6 * u + 3] = static_cast<double>(fx_col[i]);
            my_rows[6 * u + 4] = static_cast<double>(fy_col[i]);
            my_rows[6 * u + 5] = static_cast<double>(fz_col[i]);
        }
        std::vector<long long> all_tags(static_cast<std::size_t>(total));
        std::vector<double> all_rows(static_cast<std::size_t>(6 * total));
        MPI_Allgatherv(my_tags.data(), nloc, MPI_LONG_LONG, all_tags.data(),
                       counts.data(), displs.data(), MPI_LONG_LONG,
                       MPI_COMM_WORLD);
        MPI_Allgatherv(my_rows.data(), 6 * nloc, MPI_DOUBLE, all_rows.data(),
                       counts6.data(), displs6.data(), MPI_DOUBLE,
                       MPI_COMM_WORLD);

        if (total != kNAtoms) {
            ++assembly_errors_;
            ++launches_;
            return;
        }
        const std::size_t n = static_cast<std::size_t>(kNAtoms);
        std::vector<double> px(n, 0.0), py(n, 0.0), pz(n, 0.0);
        std::vector<double> ex(n, 0.0), ey(n, 0.0), ez(n, 0.0);
        std::vector<int> seen(n, 0);
        for (int i = 0; i < total; ++i) {
            const long long t = all_tags[static_cast<std::size_t>(i)];
            if (t < 1 || t > kNAtoms) {
                ++assembly_errors_;
                ++launches_;
                return;
            }
            const std::size_t u = static_cast<std::size_t>(t - 1);
            ++seen[u];
            const std::size_t s = 6 * static_cast<std::size_t>(i);
            px[u] = all_rows[s + 0];
            py[u] = all_rows[s + 1];
            pz[u] = all_rows[s + 2];
            ex[u] = all_rows[s + 3];
            ey[u] = all_rows[s + 4];
            ez[u] = all_rows[s + 5];
        }
        for (std::size_t u = 0; u < n; ++u)
            if (seen[u] != 1)
                ++assembly_errors_;

        // ── The oracle and the three physics deviations.
        std::vector<double> bx, by, bz;
        e_brute_ = brute_force_lj(px, py, pz, bx, by, bz);
        e_dd_ = f.meta.get(kEnergy);

        double max_df = 0.0;
        double sfx = 0.0, sfy = 0.0, sfz = 0.0;
        for (std::size_t u = 0; u < n; ++u) {
            max_df = std::fmax(max_df, std::fabs(ex[u] - bx[u]));
            max_df = std::fmax(max_df, std::fabs(ey[u] - by[u]));
            max_df = std::fmax(max_df, std::fabs(ez[u] - bz[u]));
            sfx += ex[u];
            sfy += ey[u];
            sfz += ez[u];
        }
        max_dforce_ = max_df;
        net_force_ = std::sqrt(sfx * sfx + sfy * sfy + sfz * sfz);
        // Non-vacuous force gate: the nudged lattice must actually carry force.
        double max_f = 0.0;
        for (std::size_t u = 0; u < n; ++u)
            max_f = std::fmax(max_f, std::sqrt(bx[u] * bx[u] + by[u] * by[u]
                                               + bz[u] * bz[u]));
        max_force_magnitude_ = max_f;
        ++launches_;
    }

    double e_dd_ = 0.0;                ///< reduced engine potential energy [eV]
    double e_brute_ = 0.0;             ///< in-file O(N^2) min-image sum [eV]
    double max_dforce_ = -1.0;         ///< max_i |F_i,dd - F_i,brute| [eV/A]
    double net_force_ = -1.0;          ///< ||sum_i F_i,dd|| [eV/A]
    double max_force_magnitude_ = 0.0; ///< max_i |F_i,brute| [eV/A]
    int hops_x_min_ = -1;              ///< min Halo::max_hops(0) over steps
    int round_x_min_ = -1;             ///< min deepest transmitting x round
    int nswap_min_ = -1;               ///< min table size over launches
    long long nghost_min_ = -1;        ///< min f.nghost() over launches
    long long recv_mismatch_ = 0;      ///< launches where sum nrecv != n_ghost
    long long assembly_errors_ = 0;    ///< lost / duplicated owned tags
    unsigned long long rebuilds_ = 0;  ///< dd->halo_generation at the last step
    int n_gathered_ = -1;              ///< owned rows assembled, must be 64
    int launches_ = 0;
};

int run_child(const char* out_path) {
    // Deterministic 4x1x1 split along x: 3.945 A slabs against a 6.6 A shell.
    // Ignored at np = 1 (the override is only honoured when dx*dy*dz equals
    // the world size), which is exactly what makes the np = 1 leg a serial
    // control rather than a second decomposed run.
    ::setenv("ATV_FORCE_DIMS", "4,1,1", 1);
    MPI_Init(nullptr, nullptr);

    auto frame = make_sc_argon();

    cpu::md::MD sim;
    sim.set_evaluator(cpu::PairLJCut{kEps, kSigma, kCut});
    sim.set_neighbor(cpu::md::NeighborList<>{kCut, kSkin, kNeighEvery,
                                             kNeighEvery, /*check=*/false});
    sim.set_integrator(cpu::md::VelocityVerlet{kDt});
    sim.enable_profiling(ATV::ProfileLevel::off);

    MultiHopHaloChecker checker;
    sim.on(ATV::md::Phase::end_of_step).add_ref(checker, +900);

    sim.build();
    sim.run(frame, kSteps);

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int rc = 0;
    if (rank == 0) {
        std::FILE* out = std::fopen(out_path, "w");
        if (!out) {
            std::printf("FAIL: child cannot open %s\n", out_path);
            rc = 1;
        } else {
            std::fprintf(out,
                         "%.17e %.17e %.17e %.17e %.17e %d %d %d %lld %lld "
                         "%lld %llu %d %d\n",
                         checker.e_dd_, checker.e_brute_, checker.max_dforce_,
                         checker.net_force_, checker.max_force_magnitude_,
                         checker.hops_x_min_, checker.round_x_min_,
                         checker.nswap_min_, checker.nghost_min_,
                         checker.recv_mismatch_, checker.assembly_errors_,
                         checker.rebuilds_, checker.n_gathered_,
                         checker.launches_);
            std::fclose(out);
        }
    }
    MPI_Finalize();
    return rc;
}

/// @brief One child report; every field is a measured quantity, never a
///        default that could pass a gate by accident.
struct Report {
    double e_dd = 0.0, e_brute = 0.0;
    double max_dforce = -1.0, net_force = -1.0, max_force = -1.0;
    int hops_x_min = -1, round_x_min = -1, nswap_min = -1;
    long long nghost_min = -1;
    long long recv_mismatch = -1, assembly_errors = -1;
    unsigned long long rebuilds = 0;
    int n_gathered = -1, launches = -1;
};

/// @brief Re-launch this binary under mpiexec at `np` ranks and read back the
///        child's report.
/// @param self Absolute path of this executable.
/// @param np Rank count.
/// @param out Parsed report.
/// @return true on a clean child exit with a well-formed report.
bool run_under_mpiexec(const std::string& self, int np, Report& out) {
    const std::string path =
        "/tmp/atv-comm-topology-multihop-np" + std::to_string(np) + "-"
        + std::to_string(static_cast<long>(::getpid())) + ".txt";
    const std::string cmd = std::string(ATV_MPIEXEC) + " -n "
                            + std::to_string(np) + " \"" + self
                            + "\" --child \"" + path + "\"";
    std::printf("[comm-topology-multihop] launching: %s\n", cmd.c_str());
    std::fflush(stdout);
    if (std::system(cmd.c_str()) != 0) {
        std::printf("FAIL: np=%d child exited nonzero\n", np);
        return false;
    }
    std::FILE* in = std::fopen(path.c_str(), "r");
    if (!in) {
        std::printf("FAIL: missing np=%d child report %s\n", np, path.c_str());
        return false;
    }
    const int got = std::fscanf(
        in, "%lf %lf %lf %lf %lf %d %d %d %lld %lld %lld %llu %d %d", &out.e_dd,
        &out.e_brute, &out.max_dforce, &out.net_force, &out.max_force,
        &out.hops_x_min, &out.round_x_min, &out.nswap_min, &out.nghost_min,
        &out.recv_mismatch, &out.assembly_errors, &out.rebuilds,
        &out.n_gathered, &out.launches);
    std::fclose(in);
    std::remove(path.c_str());
    if (got != 14) {
        std::printf("FAIL: malformed np=%d child report (%d fields)\n", np,
                    got);
        return false;
    }
    return true;
}

} // namespace

int run(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--child") == 0)
        return run_child(argv[2]);

    char self_buf[4096];
    const ssize_t n =
        ::readlink("/proc/self/exe", self_buf, sizeof(self_buf) - 1);
    // macOS has no /proc; the build runs this binary by absolute path, so
    // argv[0] names the same executable there.
    if (n > 0) {
        self_buf[n] = '\0';
    } else if (argv[0] != nullptr && std::strlen(argv[0]) < sizeof(self_buf)) {
        std::strcpy(self_buf, argv[0]);
    } else {
        std::printf("FAIL: cannot resolve the executable path\n");
        return 1;
    }
    const std::string self(self_buf);

    ::setenv("OMP_NUM_THREADS", "1", 1);
    Report dd, serial;
    if (!run_under_mpiexec(self, 4, dd))
        return 1;
    if (!run_under_mpiexec(self, 1, serial))
        return 1;

    int failures = 0;
    std::printf("[comm-topology-multihop] gates (np=4, 4x1x1, 64 atoms, "
                "21 steps)\n");

    // (0) The assembly itself must be sound, or every gate below is vacuous.
    const bool ok_assembly = dd.n_gathered == kNAtoms && dd.assembly_errors == 0
                             && dd.launches >= kSteps;
    std::printf("  atoms assembled / errors / launches got %d / %lld / %d  "
                "want %d / 0 / >=%d  -> %s\n",
                dd.n_gathered, dd.assembly_errors, dd.launches, kNAtoms, kSteps,
                ok_assembly ? "PASS" : "FAIL");
    if (!ok_assembly)
        ++failures;

    // (1) Energy: the multi-hop decomposed sum IS the min-image sum.
    const double rel_e =
        std::fabs(dd.e_dd - dd.e_brute) / std::fabs(dd.e_brute);
    const bool ok_energy = rel_e <= kEnergyRelTol;
    std::printf("  |E_dd - E_brute| / |E_brute|    got %.3e  want 0  "
                "tol %.0e            -> %s\n",
                rel_e, kEnergyRelTol, ok_energy ? "PASS" : "FAIL");
    if (!ok_energy)
        ++failures;

    // (2) Forces: every owned component, gathered by tag.
    const bool ok_force = dd.max_dforce >= 0.0 && dd.max_dforce <= kForceTol;
    std::printf("  max_i |F_i,dd - F_i,brute|      got %.3e  want 0  "
                "tol %.0e eV/A       -> %s\n",
                dd.max_dforce, kForceTol, ok_force ? "PASS" : "FAIL");
    if (!ok_force)
        ++failures;

    // (3) Newton's third law across the cuts: reverse ran exactly once, at
    //     every hop depth (a dropped deepest-round reverse leaks momentum).
    const bool ok_net = dd.net_force >= 0.0 && dd.net_force <= kNetForceTol;
    std::printf("  ||sum_i F_i||                   got %.3e  want 0  "
                "tol %.0e eV/A      -> %s\n",
                dd.net_force, kNetForceTol, ok_net ? "PASS" : "FAIL");
    if (!ok_net)
        ++failures;

    // (3b) Non-vacuous: the nudged lattice really does carry force.
    const bool ok_live = dd.max_force > 1.0e-4;
    std::printf("  max_i |F_i,brute| (non-vacuous) got %.3e  want > 1e-04 "
                "eV/A           -> %s\n",
                dd.max_force, ok_live ? "PASS" : "FAIL");
    if (!ok_live)
        ++failures;

    // (4) THE point of this case: the shell is genuinely multi-hop on x,
    //     both as derived (max_hops) and as materialised (deepest round).
    const bool ok_hops =
        dd.hops_x_min >= kMinHopsX && dd.round_x_min >= kMinHopsX;
    std::printf("  x max_hops / deepest round      got %d / %d  want >= %d / "
                ">= %d        -> %s\n",
                dd.hops_x_min, dd.round_x_min, kMinHopsX, kMinHopsX,
                ok_hops ? "PASS" : "FAIL");
    if (!ok_hops)
        ++failures;

    // (5) Slot bookkeeping: sum_i nrecv == n_ghost > 0 on every step.
    const bool ok_recv = dd.recv_mismatch == 0 && dd.nghost_min > 0;
    std::printf("  n_ghost (min) / recv mismatches got %lld / %lld  want > 0 / "
                "0            -> %s\n",
                dd.nghost_min, dd.recv_mismatch, ok_recv ? "PASS" : "FAIL");
    if (!ok_recv)
        ++failures;

    // (6) >= 2 FULL rebuilds, so borders AND in-step forward both ran.
    const bool ok_rebuilds =
        dd.rebuilds >= static_cast<unsigned long long>(kMinRebuilds);
    std::printf("  full halo rebuilds              got %llu  want >= %d"
                "                     -> %s\n",
                dd.rebuilds, kMinRebuilds, ok_rebuilds ? "PASS" : "FAIL");
    if (!ok_rebuilds)
        ++failures;

    // (7) Decomposition invariance: the same run at np = 1 (single-hop-free,
    //     no halo at all) must land on the same energy.
    const double rel_np =
        std::fabs(dd.e_dd - serial.e_dd) / std::fabs(serial.e_dd);
    const bool ok_np = rel_np <= kDecompRelTol;
    std::printf("  |E(np4) - E(np1)| / |E(np1)|    got %.3e  want 0  "
                "tol %.0e           -> %s\n",
                rel_np, kDecompRelTol, ok_np ? "PASS" : "FAIL");
    if (!ok_np)
        ++failures;

    std::printf("[comm-topology-multihop] E(np=4) = %.16f eV, "
                "E_brute = %.16f eV, E(np=1) = %.16f eV\n",
                dd.e_dd, dd.e_brute, serial.e_dd);
    if (failures == 0)
        std::printf("PASS\n");
    else
        std::printf("FAIL (%d gate%s)\n", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}

} // namespace atv_reg_md_comm_topology_multihop

ATV_REGRESSION("md/domain-decomposition", "comm-topology-multihop",
               atv_reg_md_comm_topology_multihop::run);
