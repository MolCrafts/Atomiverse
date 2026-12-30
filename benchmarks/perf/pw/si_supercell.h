/// @file benchmarks/perf/pw/si_supercell.h
/// @brief Shared system, settings and checks of pw.si-supercell-cuda (CUDA,
///        pw.cu) and pw.si-supercell-cpu (pw_cpu.cpp): complete
///        plane-wave LSDA SCF calls on diamond-Si supercells, public API
///        only (cpu::pw::PW / cuda::pw::PW + Frame), inside the CUDA LSDA
///        envelope (restricted, fixed occupations, no smearing).
///
/// The cell is the 8-atom conventional diamond-Si cube (a = 5.43 Å)
/// replicated --size per axis (1/2/3 -> 8/64/216 atoms; default 1).
/// --param upf=PATH (default tests/data/pw/Si_lda_nc.upf, PseudoDojo ONCV
/// LDA), ecut_ry (15), k_mesh (1, points per axis, centered on Γ), tol (1e-6)
/// and max_iter (100) set the SCF. The pseudopotential parse (build) and CUDA context creation happen
/// before the samples; a sample is one run(frame) of the built method:
/// geometry-dependent setup plus the full SCF. Checks: convergence is
/// required; the energy per atom against the PseudoDojo ABINIT converged
/// E_min band, and for CUDA the energy
/// against cpu::pw::PW with the same settings.
#pragma once

#include <cmath>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <string>

#include "../core/perf.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/pw.h"
#include "atomiverse/cpu/xc/xc_functional.h"

namespace atv_perf::pw_si
{
using namespace ATV;

constexpr double kA = 5.43; // Å, conventional diamond-Si cube
/// PseudoDojo Si.djrepo deltafactor E_min of this pseudopotential, Ry per
/// 2-atom cell.
constexpr double kEminRyPerAtom = -16.916316 / 2;
/// Incomplete-basis headroom per atom: the 2-atom regression twin
/// (ecut 15 Ry, 2x2x2 k) sits 0.63 Ry/atom above E_min; the band keeps the
/// regression's 0.75 Ry/atom and rejects unit and free-atom-scale errors.
constexpr double kHeadroomRyPerAtom = 0.75;

inline cpu::Frame make_si_supercell(int n, bool tetragonal = false, std::optional<int> layers = std::nullopt)
{
    const int nz = layers.value_or(n);
    constexpr double cube[8][3] = {{0.00, 0.00, 0.00}, {0.00, 0.50, 0.50}, {0.50, 0.00, 0.50}, {0.50, 0.50, 0.00},
                                   {0.25, 0.25, 0.25}, {0.25, 0.75, 0.75}, {0.75, 0.25, 0.75}, {0.75, 0.75, 0.25}};
    // The [110], [-110], [001] cell spans half the conventional volume.
    constexpr double half[4][3] = {{0, 0, 0}, {0.5, 0.5, 0.5}, {0.5, 0, 0.25}, {0, 0.5, 0.75}};
    using Sites = std::span<const double[3]>;
    const auto frac = tetragonal ? Sites(half) : Sites(cube);
    const double width = tetragonal ? kA / std::numbers::sqrt2 : kA;
    cpu::Frame f(static_cast<int>(frac.size()) * n * n * nz);
    int i = 0;
    for (int ix = 0; ix < n; ++ix)
    {
        for (int iy = 0; iy < n; ++iy)
        {
            for (int iz = 0; iz < nz; ++iz)
            {
                for (const auto& b : frac)
                {
                    f.span(kAtom_atomic_number)[i] = 14;
                    f.span(kAtom_mass)[i] = 28.0855;
                    f.span(kAtom_x)[i] = (ix + b[0]) * width;
                    f.span(kAtom_y)[i] = (iy + b[1]) * width;
                    f.span(kAtom_z)[i] = (iz + b[2]) * kA;
                    ++i;
                }
            }
        }
    }
    f.box.set_cell(Mat3::diagonal(width * n, width * n, kA * nz));
    return f;
}

struct Settings
{
    std::string upf;
    double ecut_ry, tol;
    int k_mesh, max_iter;
};

inline Settings settings(Session& s)
{
    Settings o{s.param("upf", source_path("tests/data/pw/Si_lda_nc.upf")), s.param_number("ecut_ry", 15.0),
               s.param_number("tol", 1e-6), static_cast<int>(s.param_number("k_mesh", 1)),
               static_cast<int>(s.param_number("max_iter", 100))};
    if (!(o.ecut_ry > 0) || !(o.tol > 0) || o.k_mesh < 1 || o.max_iter < 1)
    {
        throw UsageError("--param ecut_ry, tol, k_mesh and max_iter must be "
                         "positive");
    }
    return o;
}

template <class Method>
std::unique_ptr<Method> built(const Settings& o, const cpu::Frame& frame)
{
    // LSDA: the CUDA device envelope.
    auto potential = std::make_shared<cpu::pw::UpfPseudopotential>(o.upf);
    auto m = std::make_unique<Method>(
        std::vector<std::shared_ptr<const ::ATV::electronic::NormConservingPotential>>{potential}, o.ecut_ry,
        cpu::xc::XCType::LSDA);
    m->set_k_points({{o.k_mesh, o.k_mesh, o.k_mesh}, true, false});
    m->set_convergence(o.tol);
    m->set_max_iter(o.max_iter);
    m->build(frame);
    return m;
}

inline void require(const cpu::pw::PWResult& r, const char* what)
{
    if (!std::isfinite(r.energy) || !r.converged)
    {
        throw std::runtime_error(std::string(what) + ": SCF did not converge to a finite energy "
                                                     "(raise --param max_iter)");
    }
}

/// Runs the samples on @p Method (@p sync completes device work);
/// returns the last result.
template <class Method, class Sync>
cpu::pw::PWResult run_case(Session& s, const Settings& o, const cpu::Frame& prototype, Sync sync)
{
    auto m = built<Method>(o, prototype);
    cpu::Frame frame = prototype;
    s.warmup([&] {
        m->calc_energy(frame);
        sync();
    });
    cpu::pw::PWResult last;
    double iterations = 0;
    s.measure(1, "call", [&] {
        last = m->calc_energy(frame);
        sync();
        iterations += last.iterations;
    });
    require(last, "pw");
    s.metric("atoms", prototype.nlocal(), "count");
    s.metric("k_points", last.n_kpts, "count");
    s.metric("scf_iterations", iterations, "count");
    s.metric("energy_ry", last.energy, "Ry");
    const double nat = prototype.nlocal();
    s.check_oracle("energy_per_atom_band", last.energy / nat, kEminRyPerAtom + 0.5 * kHeadroomRyPerAtom,
                   0.5 * kHeadroomRyPerAtom, 0.0, "Ry/atom",
                   "PseudoDojo ONCV-LDA Si deltafactor E_min (ABINIT, "
                   "converged basis and k) as the lower edge; incomplete "
                   "ecut/k raises the energy by less than 0.75 Ry/atom at "
                   "tutorial settings");
    return last;
}

inline int size_of(Session& s)
{
    const int n = s.size(1);
    if (n < 1 || n > 4)
        throw UsageError("--size must be in [1, 4]");
    return n;
}

} // namespace atv_perf::pw_si
