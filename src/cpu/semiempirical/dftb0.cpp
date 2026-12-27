/// @file src/cpu/semiempirical/dftb0.cpp
/// Non-SCC DFTB0 (H/C/N/O): transcribed mio-1-1 SK tables for every pair.
/// Nuclear forces are the closed-form non-SCC gradient (Hellmann–Feynman +
/// Pulay + repulsive). There is no SCC shift and no γ term.
#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/units/frame.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_mio_tables.h"
#include "atomiverse/cpu/semiempirical/internal/mio_sk_block.h"
#include "atomiverse/cpu/semiempirical/internal/mio_sk_table.h"
#include "atomiverse/semiempirical/internal/dftb0_density.h"

// Column-major GEMM, same binding as the DFTB2 density build: a rank-n_occ
// update on raw buffers, not an expression-template temporary.
extern "C" {
void dgemm_(const char* transa, const char* transb, const int* m, const int* n,
            const int* k, const double* alpha, const double* a, const int* lda,
            const double* b, const int* ldb, const double* beta, double* c,
            const int* ldc);
}

namespace ATV {
namespace cpu {
namespace semiempirical {
namespace {

using basis_data::DftbElementRow;
using basis_data::DftbPairSkRow;
using basis_data::kDftbElements;
using basis_data::kDftbNElements;
using basis_data::kDftbNPairSk;
using basis_data::kDftbPairSk;

const DftbElementRow& element_row(int z) {
    for (std::size_t i = 0; i < kDftbNElements; ++i)
        if (kDftbElements[i].z == z)
            return kDftbElements[i];
    throw std::runtime_error("DFTB0: unsupported element Z=" + std::to_string(z)
                             + " (static mio-1-1 tables cover H/C/N/O only)");
}

const DftbPairSkRow& pair_sk(int za, int zb) {
    for (std::size_t i = 0; i < kDftbNPairSk; ++i)
        if (kDftbPairSk[i].z_a == za && kDftbPairSk[i].z_b == zb)
            return kDftbPairSk[i];
    throw std::runtime_error("DFTB0: no SK table for pair Z="
                             + std::to_string(za) + "-" + std::to_string(zb));
}

} // namespace

struct DFTB0::Workspace {
    explicit Workspace(const Frame& f);
    bool matches(const Frame& f) const;
    void solve(const Frame& f, bool want_forces);
    void assemble(const Frame& f);
    void analytic_forces(const Frame& f);

    int n_at = 0, n_ao = 0, n_occ = 0;
    // Interleave adjacent rows to expose independent FMA chains.
    static constexpr int tile = 16;
    std::vector<int> species, ao0;
    std::vector<unsigned char> needed;
    std::vector<int> active_columns, active_count;
    std::vector<const DftbElementRow*> el;
    linalg::RealMatrix H0, S, P, W;
    struct Derivatives {
        linalg::RealMatrix dH0[3], dS[3];
    };
    std::vector<Derivatives> derivatives;
    std::unique_ptr<linalg::GeneralizedEigenSolver> eigen;
    std::vector<double> scratch, charges, fx, fy, fz;
    double energy = 0;
};

DFTB0::Workspace::Workspace(const Frame& f) {
    if (f.nlocal() < 1 || f.nlocal() > std::numeric_limits<int>::max() / 8)
        throw std::invalid_argument("DFTB0: invalid atom count");
    n_at = static_cast<int>(f.nlocal());
    const auto type = f.span(kAtom_atomic_number);
    species.assign(type.data(), type.data() + n_at);
    el.resize(n_at);
    ao0.resize(n_at + 1, 0);
    int n_elec = 0;
    for (int a = 0; a < n_at; ++a) {
        el[a] = &element_row(type[a]);
        n_elec += static_cast<int>(el[a]->n_val);
        ao0[a + 1] = ao0[a] + el[a]->n_ao;
    }
    if (n_elec % 2)
        throw std::invalid_argument(
            "DFTB0: odd valence electron count not supported");
    n_ao = ao0.back();
    n_occ = n_elec / 2;
    eigen = std::make_unique<linalg::GeneralizedEigenSolver>(n_ao);
    const auto n = static_cast<std::size_t>(n_ao);
    H0.resize({n, n});
    S.resize({n, n});
    P.resize({n, n});
    W.resize({n, n});
#ifdef _OPENMP
    derivatives.resize(std::clamp(n_at / 4, 1, omp_get_max_threads()));
#else
    derivatives.resize(1);
#endif
    for (auto& block : derivatives)
        for (int k = 0; k < 3; ++k) {
            block.dH0[k].resize({4, 4});
            block.dS[k].resize({4, 4});
        }
    needed.resize(n * n);
    active_count.resize((n + tile - 1) / tile);
    active_columns.resize(active_count.size() * n);
    scratch.resize(3 * n * static_cast<std::size_t>(n_occ));
    charges.resize(n_at);
    fx.resize(n_at);
    fy.resize(n_at);
    fz.resize(n_at);
}

bool DFTB0::Workspace::matches(const Frame& f) const {
    if (f.nlocal() != n_at)
        return false;
    const auto type = f.span(kAtom_atomic_number);
    return std::equal(species.begin(), species.end(), type.data());
}

/// Non-SCC total energy and occupied eigenvectors at the current geometry.
/// \f$E = \sum_i 2\varepsilon_i + E_\mathrm{rep}\f$ [eV]. One min-image per
/// pair — the same geometry the force walk differentiates.
void DFTB0::Workspace::assemble(const Frame& f) {
    const auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
    const auto type = f.span(kAtom_atomic_number);
    std::fill(needed.begin(), needed.end(), 0);
    H0.fill(0.0);
    S.fill(0.0);
    // Match the CUDA bond norm in both walks. A one-ulp radius change
    // is amplified by the 1e-5 Å radial difference in MioSkTable.
    auto dist_vec = [&](int i, int j, double& dx, double& dy, double& dz) {
        dx = static_cast<double>(x[j] - x[i]);
        dy = static_cast<double>(y[j] - y[i]);
        dz = static_cast<double>(z[j] - z[i]);
        f.box.min_image(dx, dy, dz);
        return std::sqrt(std::fma(dz, dz, std::fma(dx, dx, dy * dy)));
    };

    // One owner per diagonal and unordered pair writes both directed
    // blocks. Cycle through the triangular rows to distribute long rows.
#ifdef _OPENMP
    const int workers = std::clamp(n_at / 4, 1, omp_get_max_threads());
#pragma omp parallel for schedule(static, 1)                                   \
    num_threads(workers) if (workers > 1)
#endif
    for (int a = 0; a < n_at; ++a) {
        const auto& ea = *el[static_cast<std::size_t>(a)];
        const int ia = ao0[static_cast<std::size_t>(a)];
        H0(ia, ia) = ea.e_s;
        S(ia, ia) = 1.0;
        if (ea.n_ao == 4) {
            for (int p = 1; p < 4; ++p) {
                H0(ia + p, ia + p) = ea.e_p;
                S(ia + p, ia + p) = 1.0;
            }
        }
        for (int b = a + 1; b < n_at; ++b) {
            const auto& eb = *el[static_cast<std::size_t>(b)];
            double dx, dy, dz;
            const double r = dist_vec(a, b, dx, dy, dz);
            const double rcut = internal::MioSkTable{ea.z, eb.z}.cutoff();
            if (r > rcut)
                continue;
            const int ib = ao0[static_cast<std::size_t>(b)];
            // A zero angular factor can have a nonzero derivative. Keep
            // the entire in-range block, including structural zeros.
            for (int j = ib; j < ib + eb.n_ao; ++j)
                std::fill_n(needed.data() + std::size_t(j) * n_ao + ia, ea.n_ao,
                            1);
            const auto& sk_ab = pair_sk(type[a], type[b]);
            const auto& sk_ba = pair_sk(type[b], type[a]);
            internal::MioSketchPair{ea, eb, sk_ab}.add_block(dx, dy, dz, r, H0,
                                                             S, ia, ib);
            internal::MioSketchPair{eb, ea, sk_ba}.add_block(-dx, -dy, -dz, r,
                                                             H0, S, ib, ia);
        }
    }

    eigen->solve(H0, S);
    const auto& eps = eigen->eigenvalues();

    double e_band = 0;
    for (int o = 0; o < n_occ; ++o)
        e_band += 2.0 * eps(o);

    double e_repulsive = 0;
    for (int a = 0; a < n_at; ++a)
        for (int b = a + 1; b < n_at; ++b) {
            double dx, dy, dz;
            const double r = dist_vec(a, b, dx, dy, dz);
            e_repulsive += internal::MioSkTable{type[a], type[b]}.repulsive(r);
        }

    energy = e_band + e_repulsive;
}

void DFTB0::Workspace::solve(const Frame& f, bool want_forces) {
    const auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
    for (int a = 0; a < n_at; ++a) {
        if (!std::isfinite(x[a]) || !std::isfinite(y[a])
            || !std::isfinite(z[a]))
            throw std::invalid_argument("DFTB0: non-finite position");
        for (int b = a + 1; b < n_at; ++b) {
            double dx = x[b] - x[a], dy = y[b] - y[a], dz = z[b] - z[a];
            f.box.min_image(dx, dy, dz);
            if (!(dx * dx + dy * dy + dz * dz > 1e-24))
                throw std::invalid_argument("DFTB0: coincident atoms");
        }
    }
    assemble(f);
    const auto* c = eigen->eigenvectors().data();
    constexpr double two = 2, one = 1, zero = 0;
    if (!want_forces) {
        dgemm_("N", "T", &n_ao, &n_ao, &n_occ, &two, c, &n_ao, c, &n_ao, &zero,
               P.data(), &n_ao);
    } else {
        ATV::semiempirical::internal::Dftb0Density density{
            n_ao, n_occ, c, eigen->eigenvalues().data()};
        const auto size = density.n * density.occ;
        double *sc = scratch.data(), *low = sc + size, *r = low + size;
        // Each pass has n² * occ inner iterations. Give a worker enough
        // compensated products to amortize team startup. Cyclic columns keep
        // output writes contiguous and leave each dot product in order.
#ifdef _OPENMP
        constexpr std::ptrdiff_t products_per_worker = 32768;
        const int workers = static_cast<int>(std::clamp<std::ptrdiff_t>(
            size * density.n / products_per_worker, 1, omp_get_max_threads()));
#endif
        auto columns = [&](int count, auto apply) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1)                                   \
    num_threads(workers) if (workers > 1)
#endif
            for (int j = 0; j < count; ++j) {
                const auto offset = j * density.n;
                int i = 0;
                for (; i + tile <= n_ao; i += tile)
                    apply.template operator()<tile>(offset + i);
                for (; i < n_ao; ++i)
                    apply.template operator()<1>(offset + i);
            }
        };
        // SK cutoffs leave exact zeros in both matrices. Scan each row
        // tile once for all occupied orbitals, retaining the summation order.
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers) if (workers > 1)
#endif
        for (int i = 0; i < n_ao; i += tile) {
            auto* active = active_columns.data() + (i / tile) * density.n;
            int count = 0;
            for (int k = 0; k < n_ao; ++k) {
                for (int t = i; t < std::min(i + tile, n_ao); ++t) {
                    if (H0(t, k) != 0 || S(t, k) != 0) {
                        active[count++] = k;
                        break;
                    }
                }
            }
            active_count[i / tile] = count;
        }
        columns(n_occ, [&]<int width>(std::ptrdiff_t id) {
            const auto block = (id % density.n) / tile;
            density.residual<width>(id, H0.data(), S.data(), sc, low, r,
                                    active_columns.data() + block * density.n,
                                    active_count[block]);
        });
        // The residual is already compensated. Project it with BLAS and
        // reserve compensated products for one triangle of O^T S O.
        dgemm_("T", "N", &n_ao, &n_occ, &n_ao, &one, c, &n_ao, r, &n_ao, &zero,
               W.data(), &n_ao);
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers) if (workers > 1)
#endif
        for (int j = 0; j < n_ao; ++j)
            for (int i = 0; i < n_ao; ++i)
                H0(i, j) = c[j + i * density.n];
        columns(n_occ, [&]<int width>(std::ptrdiff_t id) {
            if (id % density.n <= id / density.n)
                density.metric_tile<width>(id, sc, low, H0.data(), r);
        });
        columns(n_occ, [&]<int width>(std::ptrdiff_t id) {
            auto j = id / density.n;
            for (int t = 0; t < width; ++t) {
                auto i = id % density.n + t;
                double metric =
                    i < n_occ ? r[std::min(i, j) + density.n * std::max(i, j)]
                              : 0;
                density.apply(id + t, W.data()[id + t], metric, P.data(),
                              W.data());
            }
        });
        dgemm_("N", "N", &n_ao, &n_occ, &n_ao, &one, c, &n_ao, P.data(), &n_ao,
               &zero, sc, &n_ao);
        dgemm_("N", "N", &n_ao, &n_occ, &n_ao, &one, c, &n_ao, W.data(), &n_ao,
               &zero, low, &n_ao);
        columns(n_ao, [&]<int width>(std::ptrdiff_t id) {
            // Forces visit only a < b. Keep whole tiles crossing the
            // diagonal and cycle columns across workers for load balance.
            auto i = id % density.n, j = id / density.n;
            if (i > j)
                return;
            if (i + width <= j
                && std::none_of(needed.data() + id, needed.data() + id + width,
                                [](auto v) { return v; }))
                return;
            density.contract<width>(id, sc, low, P.data(), W.data());
        });
    }
    for (int a = 0; a < n_at; ++a) {
        double population = 0;
        for (int mu = ao0[a]; mu < ao0[a + 1]; ++mu)
            for (int nu = 0; nu < n_ao; ++nu)
                if (S(mu, nu) != 0)
                    population +=
                        P(std::min(mu, nu), std::max(mu, nu)) * S(mu, nu);
        charges[a] = el[a]->n_val - population;
        if (!std::isfinite(charges[a]))
            throw std::runtime_error("DFTB0: non-finite Mulliken charge");
    }
    if (!std::isfinite(energy))
        throw std::runtime_error("DFTB0: non-finite energy");
    if (want_forces) {
        std::fill(fx.begin(), fx.end(), 0.0);
        std::fill(fy.begin(), fy.end(), 0.0);
        std::fill(fz.begin(), fz.end(), 0.0);
        analytic_forces(f);
        for (int a = 0; a < n_at; ++a)
            if (!std::isfinite(fx[a]) || !std::isfinite(fy[a])
                || !std::isfinite(fz[a]))
                throw std::runtime_error("DFTB0: non-finite force");
    }
}

/// Closed-form \f$F = -\nabla E\f$ [eV/Å] at the non-SCC density.
///
/// Elstner et al., Phys. Rev. B 58, 7260 (1998), the band + repulsive piece
/// of Eq. (15) with the second-order charge term absent. The Hamiltonian is
/// pure \f$H^0\f$ (no SCC shift on \f$S\f$), so
/// \f$\partial E/\partial R = \mathrm{Tr}(P\,\partial H^0) -
/// \mathrm{Tr}(W\,\partial S) + \partial E_\mathrm{rep}\f$.
/// Only the A→B block is built; the B→A block is its transpose at \f$-R\f$,
/// and the two contributions are equal, hence the factor 2. \f$P\f$ and
/// \f$W\f$ already carry the closed-shell occupation 2.
void DFTB0::Workspace::analytic_forces(const Frame& f) {
    const auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
    const auto type = f.span(kAtom_atomic_number);
    // The density scratch is free. Its n_ao * n_occ triples cover the
    // strict triangle since each atom supplies at least one AO and electron.
#ifdef _OPENMP
    const int workers =
        std::min(static_cast<int>(derivatives.size()), omp_get_max_threads());
#pragma omp parallel for schedule(static, 1)                                   \
    num_threads(workers) if (workers > 1)
#endif
    for (int a = 0; a < n_at; ++a) {
#ifdef _OPENMP
        auto& [dH0, dS] = derivatives[omp_get_thread_num()];
#else
        auto& [dH0, dS] = derivatives.front();
#endif
        auto* pair = scratch.data()
                     + 3 * static_cast<std::size_t>(a) * (2 * n_at - a - 1) / 2;
        const auto& ea = *el[static_cast<std::size_t>(a)];
        const int ia = ao0[static_cast<std::size_t>(a)];
        const int na = ea.n_ao;
        for (int b = a + 1; b < n_at; ++b) {
            const auto& eb = *el[static_cast<std::size_t>(b)];
            const int ib = ao0[static_cast<std::size_t>(b)];
            const int nb = eb.n_ao;
            double dx = static_cast<double>(x[b] - x[a]);
            double dy = static_cast<double>(y[b] - y[a]);
            double dz = static_cast<double>(z[b] - z[a]);
            f.box.min_image(dx, dy, dz);
            const double r =
                std::sqrt(std::fma(dz, dz, std::fma(dx, dx, dy * dy)));
            if (r < 1e-12) {
                pair = std::fill_n(pair, 3, 0.0);
                continue;
            }
            const double dir[3] = {dx / r, dy / r, dz / r};
            // ∂E/∂R_a for this pair (F_b = −F_a). No γ, no SCC shift.
            std::array<double, 3> Fa = {0, 0, 0};

            const double rcut = internal::MioSkTable{ea.z, eb.z}.cutoff();
            if (r <= rcut) {
                const auto& sk = pair_sk(type[a], type[b]);
                internal::MioSketchPair{ea, eb, sk}.set_block_derivative(
                    dx, dy, dz, r, dH0, dS, 0, 0);
                for (int k = 0; k < 3; ++k) {
                    double acc = 0;
                    for (int i = 0; i < na; ++i)
                        for (int j = 0; j < nb; ++j) {
                            const double dh = dH0[k](i, j);
                            const double ds = dS[k](i, j);
                            acc +=
                                P(ia + i, ib + j) * dh - W(ia + i, ib + j) * ds;
                        }
                    Fa[static_cast<std::size_t>(k)] += 2.0 * acc;
                }
            }

            const double dErep_dr =
                internal::MioSkTable{type[a], type[b]}.d_repulsive_dr(r);
            for (int k = 0; k < 3; ++k)
                Fa[static_cast<std::size_t>(k)] += dErep_dr * dir[k];

            pair = std::copy(Fa.begin(), Fa.end(), pair);
        }
    }

    // Scatter in the original pair order without concurrent atom updates.
    const auto* Fa = scratch.data();
    for (int a = 0; a < n_at; ++a) {
        for (int b = a + 1; b < n_at; ++b, Fa += 3) {
            fx[a] += static_cast<AccReal>(Fa[0]);
            fy[a] += static_cast<AccReal>(Fa[1]);
            fz[a] += static_cast<AccReal>(Fa[2]);
            fx[b] -= static_cast<AccReal>(Fa[0]);
            fy[b] -= static_cast<AccReal>(Fa[1]);
            fz[b] -= static_cast<AccReal>(Fa[2]);
        }
    }
}

DFTB0::DFTB0() = default;
DFTB0::~DFTB0() = default;
DFTB0::DFTB0(DFTB0&&) noexcept = default;
DFTB0& DFTB0::operator=(DFTB0&&) noexcept = default;

void DFTB0::prepare(const Frame& frame) {
    if (units::needs_conversion(frame, "electronic")) {
        auto native = units::convert(frame, "electronic");
        prepare(native);
        return;
    }
    if (!workspace_ || !workspace_->matches(frame))
        workspace_ = std::make_unique<Workspace>(frame);
}

void DFTB0::build(const BuildContext& ctx) { prepare(ctx.frame); }

void DFTB0::evaluate(const Frame& frame, bool want_forces) {
    if (units::needs_conversion(frame, "electronic")) {
        auto native = units::convert(frame, "electronic");
        evaluate(native, want_forces);
        return;
    }
    energy_ = std::numeric_limits<double>::quiet_NaN();
    prepare(frame);
    workspace_->solve(frame, want_forces);
    energy_ = workspace_->energy;
}

void DFTB0::publish(Frame& frame, bool want_forces, bool accumulate) const {
    auto q = frame.span(kAtom_charge);
    auto fx = frame.span(kAtom_fx), fy = frame.span(kAtom_fy),
         fz = frame.span(kAtom_fz);
    for (int a = 0; a < workspace_->n_at; ++a) {
        q[a] = workspace_->charges[a];
        if (want_forces) {
            fx[a] = (accumulate ? fx[a] : 0.0) + workspace_->fx[a];
            fy[a] = (accumulate ? fy[a] : 0.0) + workspace_->fy[a];
            fz[a] = (accumulate ? fz[a] : 0.0) + workspace_->fz[a];
        }
    }
    frame.meta.get(kEnergy) =
        (accumulate ? frame.meta.get(kEnergy) : 0.0) + energy_;
    frame.meta.get(kEnergyElectronic) =
        (accumulate ? frame.meta.get(kEnergyElectronic) : 0.0) + energy_;
}

void DFTB0::run(const Frame& frame) { evaluate(frame, false); }

void DFTB0::run(Frame& frame) {
    if (units::needs_conversion(frame, "electronic")) {
        units::evaluate_in(frame, "electronic",
                           [&](Frame& native) { run(native); });
        return;
    }
    evaluate(frame, false);
    publish(frame, false, false);
}

void DFTB0::forces(Frame& frame) {
    if (units::needs_conversion(frame, "electronic")) {
        units::evaluate_in(frame, "electronic",
                           [&](Frame& native) { forces(native); });
        return;
    }
    evaluate(frame, true);
    publish(frame, true, false);
}

void DFTB0::launch(const LaunchContext& ctx) {
    if (units::needs_conversion(ctx.frame, "electronic")) {
        units::evaluate_in(ctx.frame, "electronic", [&](Frame& native) {
            std::optional<Runtime::ScopedFrame> binding;
            if (ctx.runtime.exec.runtime)
                binding.emplace(*ctx.runtime.exec.runtime, native);
            launch({ctx.runtime, native, ctx.stage, ctx.step,
                    ctx.forces_requested, ctx.stress_requested});
        });
        return;
    }

    evaluate(ctx.frame, ctx.forces_requested);
    publish(ctx.frame, ctx.forces_requested, true);
}

std::span<const double> DFTB0::last_charges() const {
    if (!std::isfinite(energy_) || !workspace_)
        return {};
    return workspace_->charges;
}

} // namespace semiempirical
} // namespace cpu
} // namespace ATV
