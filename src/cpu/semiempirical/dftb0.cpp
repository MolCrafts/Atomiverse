/// @file src/cpu/semiempirical/dftb0.cpp
/// Non-SCC DFTB0 (H/C/N/O): mio-1-1 or 3ob-3-1 SK tables for every pair.
/// Nuclear forces are the closed-form non-SCC gradient (Hellmann–Feynman +
/// Pulay + repulsive). There is no SCC shift and no γ term.
#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "atomiverse/cpu/communication/comm.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/frame/pbc.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/units/frame.h"
#include "dftb0_lattice.h"
#include "result_units.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_mio_tables.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"
#include "atomiverse/cpu/semiempirical/internal/factored_orbitals.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"
#include "atomiverse/cpu/semiempirical/internal/mio_sk_block.h"
#include "atomiverse/cpu/semiempirical/internal/mio_sk_table.h"
#include "atomiverse/semiempirical/internal/dftb0_density.h"

// Column-major GEMM, same binding as the DFTB2 density build: a rank-n_occ
// update on raw buffers, not an expression-template temporary.

namespace ATV::cpu::semiempirical
{
namespace
{

using basis_data::DftbElementRow;
using basis_data::kDftbElements;

constexpr auto bohr = units::PhysicalUnits::from_style(units::Style::electron).length();

const DftbElementRow& element_row(int z)
{
    for (const auto& kDftbElement : kDftbElements)
    {
        if (kDftbElement.z == z)
            return kDftbElement;
    }
    throw std::runtime_error("DFTB0: unsupported element Z=" + std::to_string(z) +
                             " (static mio-1-1 tables cover H/C/N/O only)");
}

} // namespace

struct DFTB0::Workspace
{
    explicit Workspace(const Frame& f, const DFTB0& method);
    [[nodiscard]] int update_basis(const Frame& f, const DFTB0& method);
    void solve(const Frame& f, bool want_forces);
    template <class Element>
    void solve_cluster(const internal::DftbImages& images, const std::vector<const Element*>& elements,
                       bool want_forces);
    template <class Element>
    void cluster_forces(const internal::DftbImages& images, const std::vector<const Element*>& elements, int active);
    void assemble(const Frame& f);
    void analytic_forces(const Frame& f);

    int n_at = 0, n_ao = 0, n_occ = 0, electrons = 0;
    std::vector<int> ao0;
    std::vector<const DftbElementRow*> el;
    linalg::RealMatrix H0, S, P, W;
    struct Derivatives
    {
        linalg::RealMatrix dH0[3], dS[3];
    };
    std::vector<Derivatives> derivatives;
    std::vector<const internal::Dftb3obElement*> threeob;
    std::unique_ptr<internal::FactoredOrbitals> orbitals;
    linalg::RealVector spectrum;
    std::vector<double> populations;
    std::optional<internal::Gfn1Filling> filling;
    std::vector<double> integer_occupations;
    struct Row
    {
        // Radius and displacement in the table units (mio Å, 3ob Bohr).
        std::vector<std::array<double, 4>> nearest;
        std::vector<int> owners;
        std::vector<std::array<double, 3>> forces;

        // A short cell can supply several shifted rows of the same owner.
        // Reset only touched slots. Lexicographic order settles equal radii.
        template <bool mio>
        void bonds(const internal::DftbImages& images, int a, auto visit)
        {
            owners.clear();
            auto consider = [&](int b, double x, double y, double z, double r) {
                if (b <= a)
                    return;
                auto& best = nearest[b];
                const std::array candidate{r, x, y, z};
                if (std::isinf(best[0]))
                {
                    owners.push_back(b);
                }
                else if (best < candidate)
                {
                    return;
                }
                best = candidate;
            };
            if constexpr (mio)
            {
                const double cutoff = internal::Dftb0Lattice::cutoff();
                images.for_each(a, cutoff * cutoff, [&](int b, double x, double y, double z, double r2) {
                    consider(b, x, y, z, std::sqrt(r2));
                });
            }
            else
            {
                images.bonds(a, consider);
            }
            for (int b : owners)
            {
                auto& best = nearest[b];
                visit(b, best);
                best[0] = std::numeric_limits<double>::infinity();
            }
        }
    };
    std::vector<Row> rows;
    std::unique_ptr<linalg::GeneralizedEigenSolver> eigen;
    std::vector<double> scratch, charges, fx, fy, fz;
    std::unique_ptr<internal::Dftb0Lattice> lattice;
    double energy = 0;
    static constexpr auto angstrom = units::PhysicalUnits::from_style("electronic").length();
    units::Unit frame_length = angstrom;
    double force_scale = 1, charge_scale = 1;

    // Only a coupling owns a private model. FramePairs borrows the provider
    // and keeps its own wrapped coordinates, communicator and image owners.
    struct QmPairs
    {
        NeighborList<> neighbor;
        FramePairs pairs;

        QmPairs(const Frame& frame, double reach) : neighbor(reach, 0.), pairs(frame, neighbor)
        {
            pairs.context().runtime.units = units::UnitSystem::electronic();
        }
    };
    std::unique_ptr<QmPairs> qm;
};

// The driver checks coverage before binding the next Frame. Convert directly
// from the table unit so a previous Frame cannot round an exact cutoff up.
class DFTB0::LatticeRows final : public NeighborConsumer
{
  public:
    explicit LatticeRows(DftbSkSet set) : reach_(internal::Dftb0Lattice::cutoff(set) / units::kBohrInAngstrom) {}
    [[nodiscard]] AccReal neighbor_cutoff() const override { return reach_; }
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    [[nodiscard]] units::Conversion cutoff_conversion(const units::UnitSystem& run) const override
    {
        return {bohr, run.physical().length()};
    }

    void bind(Workspace* work) { work_ = work; }
    [[nodiscard]] double frame_cutoff() const { return work_ ? units::convert(reach_, bohr, work_->frame_length) : 0.; }
    void prepare_neighbor_cell(const Frame& frame) const override
    {
        if (work_)
            work_->lattice->reserve(frame, frame_cutoff());
    }

  private:
    Workspace* work_ = nullptr;
    double reach_;
};

DFTB0::Workspace::Workspace(const Frame& f, const DFTB0& method)
{
    if (f.nlocal() < 1 || f.nlocal() > std::numeric_limits<int>::max() / 8)
        throw std::invalid_argument("DFTB0: invalid atom count");
    n_at = f.nlocal();
    if (method.sk_set() == DftbSkSet::ThreeOb)
    {
        threeob.resize(n_at);
    }
    else
    {
        el.resize(n_at);
    }
    ao0.resize(n_at + 1, 0);
    electrons = update_basis(f, method);
    n_ao = ao0.back();
    charges.resize(n_at);
    fx.resize(n_at);
    fy.resize(n_at);
    fz.resize(n_at);
    const double width = method.electronic_temperature() * units::kB_ev_per_k;
    if (method.boundary() == DftbBoundary::lattice)
    {
        if (method.electronic_temperature() > 0. && width == 0.)
            throw std::invalid_argument("DFTB0: electronic_temperature is too small to represent kT");
        lattice = std::make_unique<internal::Dftb0Lattice>(el, threeob, ao0, electrons, method.k_points(), width);
    }
    const auto n = static_cast<std::size_t>(n_ao);
    if (!lattice || method.electronic_temperature() == 0.)
        n_occ = electrons / 2;
    if (!lattice && method.electronic_temperature() > 0)
        filling.emplace(n_ao, n_occ, internal::Gfn1Filling::HartreeWidth{width * units::kEvInHartree});
    if (method.electronic_temperature() == 0.)
    {
        const auto points = lattice ? lattice->bands().size() : 1;
        integer_occupations.resize(points * n);
        for (std::size_t k = 0; k < points; ++k)
            std::fill_n(integer_occupations.data() + k * n, n_occ, 2.);
    }
    if (lattice)
        return;
    H0.resize({n, n});
    S.resize({n, n});
    P.resize({n, n});
#ifdef _OPENMP
    derivatives.resize(std::clamp(n_at / 4, 1, omp_get_max_threads()));
#else
    derivatives.resize(1);
#endif
    for (auto& block : derivatives)
    {
        for (int k = 0; k < 3; ++k)
        {
            block.dH0[k].resize({4, 4});
            block.dS[k].resize({4, 4});
        }
    }
    if (method.as_neighbor_consumer())
    {
        orbitals = std::make_unique<internal::FactoredOrbitals>(n);
        spectrum.resize({n});
        populations.resize(n);
        rows.resize(derivatives.size());
        for (auto& row : rows)
        {
            row.nearest.resize(n_at, {std::numeric_limits<double>::infinity(), 0., 0., 0.});
            row.owners.reserve(n_at);
            row.forces.resize(n_at);
        }
    }
    else
    {
        eigen = std::make_unique<linalg::GeneralizedEigenSolver>(n_ao);
        W.resize({n, n});
        scratch.resize(3 * n * static_cast<std::size_t>(n_occ));
    }
}

// A neighbour rebuild can reorder rows after build. The lattice solver
// references these vectors, so refresh them in place and retain its storage.
int DFTB0::Workspace::update_basis(const Frame& f, const DFTB0& method)
{
    const auto type = f.span(kAtom_atomic_number);
    std::int64_t n_elec = -static_cast<std::int64_t>(method.charge());
    for (int a = 0; a < n_at; ++a)
    {
        if (!threeob.empty())
        {
            threeob[a] = &internal::element_3ob(type[a]);
            n_elec += static_cast<int>(threeob[a]->n_val);
            ao0[a + 1] = ao0[a] + threeob[a]->n_ao;
        }
        else
        {
            el[a] = &element_row(type[a]);
            n_elec += static_cast<int>(el[a]->n_val);
            ao0[a + 1] = ao0[a] + el[a]->n_ao;
        }
    }
    if (n_elec <= 0 || n_elec > std::int64_t{2} * ao0.back())
        throw std::invalid_argument("DFTB0: charge must leave a positive electron count within the basis capacity");
    if (n_elec % 2 && (method.boundary() == DftbBoundary::cluster || method.electronic_temperature() == 0.))
        throw std::invalid_argument("DFTB0: odd electron count after charge requires an open shell");
    return static_cast<int>(n_elec);
}

/// Non-SCC total energy and occupied eigenvectors at the current geometry.
/// \f$E = \sum_i 2\varepsilon_i + E_\mathrm{rep}\f$ [eV]. One min-image per
/// pair — the same geometry the force walk differentiates.
void DFTB0::Workspace::assemble(const Frame& f)
{
    const auto x = f.span(kAtom_x);
    const auto y = f.span(kAtom_y);
    const auto z = f.span(kAtom_z);
    const auto type = f.span(kAtom_atomic_number);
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
#pragma omp parallel for schedule(static, 1) num_threads(workers) if (workers > 1)
#endif
    for (int a = 0; a < n_at; ++a)
    { // NOLINT(openmp-exception-escape): element_row accepted every species, so each SK table exists
        const auto& ea = *el[static_cast<std::size_t>(a)];
        const int ia = ao0[static_cast<std::size_t>(a)];
        H0(ia, ia) = ea.e_s;
        S(ia, ia) = 1.0;
        if (ea.n_ao == 4)
        {
            for (int p = 1; p < 4; ++p)
            {
                H0(ia + p, ia + p) = ea.e_p;
                S(ia + p, ia + p) = 1.0;
            }
        }
        for (int b = a + 1; b < n_at; ++b)
        {
            const auto& eb = *el[static_cast<std::size_t>(b)];
            double dx = 0;
            double dy = 0;
            double dz = 0;
            const double r = dist_vec(a, b, dx, dy, dz);
            const double rcut = internal::MioSkTable{ea.z, eb.z}.cutoff();
            if (r > rcut)
                continue;
            const int ib = ao0[static_cast<std::size_t>(b)];
            internal::MioSketchPair{ea, eb}.add_block(dx, dy, dz, r, H0, S, ia, ib);
            internal::MioSketchPair{eb, ea}.add_block(-dx, -dy, -dz, r, H0, S, ib, ia);
        }
    }

    eigen->solve(H0, S);
    const auto& eps = eigen->eigenvalues();

    double e_band = 0;
    for (int o = 0; o < n_occ; ++o)
        e_band += 2.0 * eps(o);

    double e_repulsive = 0;
    for (int a = 0; a < n_at; ++a)
    {
        for (int b = a + 1; b < n_at; ++b)
        {
            double dx = 0;
            double dy = 0;
            double dz = 0;
            const double r = dist_vec(a, b, dx, dy, dz);
            e_repulsive += internal::MioSkTable{type[a], type[b]}.repulsive(r);
        }
    }

    energy = e_band + e_repulsive;
}

void DFTB0::Workspace::solve(const Frame& f, bool want_forces)
{
    const auto x = f.span(kAtom_x);
    const auto y = f.span(kAtom_y);
    const auto z = f.span(kAtom_z);
    for (int a = 0; a < n_at; ++a)
    {
        if (!std::isfinite(x[a]) || !std::isfinite(y[a]) || !std::isfinite(z[a]))
            throw std::invalid_argument("DFTB0: non-finite position");
        for (int b = a + 1; b < n_at; ++b)
        {
            double dx = x[b] - x[a];
            double dy = y[b] - y[a];
            double dz = z[b] - z[a];
            f.box.min_image(dx, dy, dz);
            if (!(dx * dx + dy * dy + dz * dz > 1e-24))
                throw std::invalid_argument("DFTB0: coincident atoms");
        }
    }
    assemble(f);
    const auto* c = eigen->eigenvectors().data();
    constexpr double two = 2;
    constexpr double one = 1;
    constexpr double zero = 0;
    if (!want_forces)
    {
        dgemm_("N", "T", &n_ao, &n_ao, &n_occ, &two, c, &n_ao, c, &n_ao, &zero, P.data(), &n_ao);
    }
    else
    {
        ATV::semiempirical::internal::Dftb0Density density{n_ao, n_occ, c, eigen->eigenvalues().data()};
        const auto size = density.n * density.occ;
        double* sc = scratch.data();
        double* low = sc + size;
        double* r = low + size;
        // Each pass has n² * occ inner iterations. Give a worker enough
        // compensated products to amortize team startup. Static ranges keep
        // output writes contiguous and leave each dot product in order.
#ifdef _OPENMP
        constexpr std::ptrdiff_t products_per_worker = 32768;
        const int workers = static_cast<int>(
            std::clamp<std::ptrdiff_t>(size * density.n / products_per_worker, 1, omp_get_max_threads()));
#endif
        auto columns = [&](int count, auto apply) {
            // Interleave enough rows to expose independent FMA chains.
            constexpr int tile = 16;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1)
#endif
            for (int j = 0; j < count; ++j)
            {
                const auto offset = j * density.n;
                int i = 0;
                for (; i + tile <= n_ao; i += tile)
                    apply.template operator()<tile>(offset + i);
                for (; i < n_ao; ++i)
                    apply.template operator()<1>(offset + i);
            }
        };
        columns(n_occ,
                [&]<int width>(std::ptrdiff_t id) { density.residual<width>(id, H0.data(), S.data(), sc, low, r); });
        // H0 is dead after the residual. Reuse it for contiguous rows
        // of C transposed during the metric and residual projections.
        for (int j = 0; j < n_ao; ++j)
        {
            for (int i = 0; i < n_ao; ++i)
                H0(i, j) = c[j + i * density.n];
        }
        columns(n_occ, [&]<int width>(std::ptrdiff_t id) {
            density.correction<width>(id, sc, low, r, P.data(), W.data(), H0.data());
        });
        dgemm_("N", "N", &n_ao, &n_occ, &n_ao, &one, c, &n_ao, P.data(), &n_ao, &zero, sc, &n_ao);
        dgemm_("N", "N", &n_ao, &n_occ, &n_ao, &one, c, &n_ao, W.data(), &n_ao, &zero, low, &n_ao);
        columns(n_ao, [&]<int width>(std::ptrdiff_t id) { density.contract<width>(id, sc, low, P.data(), W.data()); });
    }
    for (int a = 0; a < n_at; ++a)
    {
        double population = 0;
        for (int mu = ao0[a]; mu < ao0[a + 1]; ++mu)
        {
            for (int nu = 0; nu < n_ao; ++nu)
                population += P(mu, nu) * S(mu, nu);
        }
        charges[a] = el[a]->n_val - population;
        if (!std::isfinite(charges[a]))
            throw std::runtime_error("DFTB0: non-finite Mulliken charge");
    }
    if (!std::isfinite(energy))
        throw std::runtime_error("DFTB0: non-finite energy");
    if (want_forces)
    {
        std::ranges::fill(fx, 0.0);
        std::ranges::fill(fy, 0.0);
        std::ranges::fill(fz, 0.0);
        analytic_forces(f);
        for (int a = 0; a < n_at; ++a)
        {
            if (!std::isfinite(fx[a]) || !std::isfinite(fy[a]) || !std::isfinite(fz[a]))
                throw std::runtime_error("DFTB0: non-finite force");
        }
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
void DFTB0::Workspace::analytic_forces(const Frame& f)
{
    const auto x = f.span(kAtom_x);
    const auto y = f.span(kAtom_y);
    const auto z = f.span(kAtom_z);
    const auto type = f.span(kAtom_atomic_number);
    // The density scratch is free. Its n_ao * n_occ triples cover the
    // strict triangle since each atom supplies at least one AO and electron.
#ifdef _OPENMP
    const int workers = std::min(static_cast<int>(derivatives.size()), omp_get_max_threads());
#pragma omp parallel for schedule(static, 1) num_threads(workers) if (workers > 1)
#endif
    for (int a = 0; a < n_at; ++a)
    { // NOLINT(openmp-exception-escape): element_row accepted every species, so each SK table exists
#ifdef _OPENMP
        auto& [dH0, dS] = derivatives[omp_get_thread_num()];
#else
        auto& [dH0, dS] = derivatives.front();
#endif
        auto* pair = scratch.data() + 3 * static_cast<std::size_t>(a) * (2 * n_at - a - 1) / 2;
        const auto& ea = *el[static_cast<std::size_t>(a)];
        const int ia = ao0[static_cast<std::size_t>(a)];
        const int na = ea.n_ao;
        for (int b = a + 1; b < n_at; ++b)
        {
            const auto& eb = *el[static_cast<std::size_t>(b)];
            const int ib = ao0[static_cast<std::size_t>(b)];
            const int nb = eb.n_ao;
            auto dx = static_cast<double>(x[b] - x[a]);
            auto dy = static_cast<double>(y[b] - y[a]);
            auto dz = static_cast<double>(z[b] - z[a]);
            f.box.min_image(dx, dy, dz);
            const double r = std::sqrt(std::fma(dz, dz, std::fma(dx, dx, dy * dy)));
            if (r < 1e-12)
            {
                pair = std::fill_n(pair, 3, 0.0);
                continue;
            }
            const double dir[3] = {dx / r, dy / r, dz / r};
            // ∂E/∂R_a for this pair (F_b = −F_a). No γ, no SCC shift.
            std::array<double, 3> Fa = {0, 0, 0};

            const double rcut = internal::MioSkTable{ea.z, eb.z}.cutoff();
            if (r <= rcut)
            {
                internal::MioSketchPair{ea, eb}.set_block_derivative(dx, dy, dz, r, dH0, dS, 0, 0);
                for (int k = 0; k < 3; ++k)
                {
                    double acc = 0;
                    for (int i = 0; i < na; ++i)
                    {
                        for (int j = 0; j < nb; ++j)
                        {
                            const double dh = dH0[k](i, j);
                            const double ds = dS[k](i, j);
                            acc += P(ia + i, ib + j) * dh - W(ia + i, ib + j) * ds;
                        }
                    }
                    Fa[static_cast<std::size_t>(k)] += 2.0 * acc;
                }
            }

            const double dErep_dr = internal::MioSkTable{type[a], type[b]}.d_repulsive_dr(r);
            for (int k = 0; k < 3; ++k)
                Fa[static_cast<std::size_t>(k)] += dErep_dr * dir[k];

            pair = std::ranges::copy(Fa, pair).out;
        }
    }

    // Scatter in the original pair order without concurrent atom updates.
    const auto* Fa = scratch.data();
    for (int a = 0; a < n_at; ++a)
    {
        for (int b = a + 1; b < n_at; ++b, Fa += 3)
        {
            fx[a] += static_cast<AccReal>(Fa[0]);
            fy[a] += static_cast<AccReal>(Fa[1]);
            fz[a] += static_cast<AccReal>(Fa[2]);
            fx[b] -= static_cast<AccReal>(Fa[0]);
            fy[b] -= static_cast<AccReal>(Fa[1]);
            fz[b] -= static_cast<AccReal>(Fa[2]);
        }
    }
}

// Work in the table units until publication. Only the lower triangles
// enter the occupied-column products for P and (only for forces) W.
template <class Element>
void DFTB0::Workspace::solve_cluster(const internal::DftbImages& images, const std::vector<const Element*>& elements,
                                     bool want_forces)
{
    constexpr bool mio = std::is_same_v<Element, DftbElementRow>;
    H0.fill(0.);
    S.fill(0.);
    double repulsion = 0.;
    bool coincident = false;
#ifdef _OPENMP
    const int workers = std::min(static_cast<int>(rows.size()), omp_get_max_threads());
#pragma omp parallel for schedule(static, 1) num_threads(workers) if (workers > 1) reduction(|| : coincident)
#endif
    for (int a = 0; a < n_at; ++a)
    { // NOLINT(openmp-exception-escape): all ordered pairs exist for the validated elements
#ifdef _OPENMP
        auto& row = rows[omp_get_thread_num()];
#else
        auto& row = rows.front();
#endif
        const auto& ea = *elements[a];
        const int ia = ao0[a];
        for (int i = 0; i < ea.n_ao; ++i)
        {
            H0(ia + i, ia + i) = i == 0 ? ea.e_s : ea.e_p;
            S(ia + i, ia + i) = 1.;
        }
        double rep = 0.;
        row.bonds<mio>(images, a, [&](int b, const auto& bond) {
            const auto& [r, x, y, z] = bond;
            if (r <= 1e-12)
            {
                coincident = true;
                return;
            }
            const auto& eb = *elements[b];
            if constexpr (mio)
            {
                const internal::MioSkTable table(ea.z, eb.z);
                rep += table.repulsive(r);
                if (r < table.cutoff())
                    internal::MioSketchPair{eb, ea}.add_block(-x, -y, -z, r, H0, S, ao0[b], ia);
            }
            else
            {
                rep += internal::rep_3ob(internal::pair_3ob(ea.z, eb.z), r);
                if (r < internal::sk_cutoff_3ob(ea.z, eb.z))
                    internal::fill_sk_block_3ob(ea, eb, ea.z, eb.z, x, y, z, r, H0, S, ia, ao0[b]);
            }
        });
        charges[a] = rep;
    }
    if (coincident)
        throw std::invalid_argument("DFTB0: coincident atoms");
    for (double rep : charges)
        repulsion += rep;
    // Retain the complete spectrum but backtransform only occupied columns.
    // H0 now holds C. Both density products need only the lower triangle.
    orbitals->factor(S);
    int active = n_occ;
    orbitals->diagonalize(H0, spectrum, [&](const auto& eps) {
        if (filling)
        {
            filling->fill(eps, mio ? units::kEvInHartree : 1.);
            active = filling->active_columns();
        }
        return active;
    });
    orbitals->backtransform(H0, active);
    // At fixed electron count the occupation derivative cancels against T dS.
    // Weight C once for both P and the energy-weighted Pulay density.
    double total = repulsion;
    for (int i = 0; i < active; ++i)
    {
        const double occupation = filling ? filling->occupations()[i] : 2.;
        total += occupation * spectrum(i);
        if (occupation != 2.)
        {
            const double scale = std::sqrt(0.5 * occupation);
            for (int j = 0; j < n_ao; ++j)
                H0(j, i) *= scale;
        }
    }
    energy = mio ? total : total * units::kHartreeInEv;
    if (!std::isfinite(energy))
        throw std::runtime_error("DFTB0: non-finite energy");
    linalg::internal::syrk_lower('N', n_ao, active, 2., H0.data(), n_ao, 0., P.data(), n_ao);
    for (int i = 0; i < n_ao; ++i)
        populations[i] = P(i, i); // unit diagonal of S
    for (int j = 0; j < n_ao; ++j)
    {
        for (int i = j + 1; i < n_ao; ++i)
        {
            const double contribution = P(i, j) * S(i, j);
            populations[i] += contribution;
            populations[j] += contribution;
        }
    }
    for (int a = 0; a < n_at; ++a)
    {
        charges[a] = elements[a]->n_val;
        for (int i = ao0[a]; i < ao0[a + 1]; ++i)
            charges[a] -= populations[i];
        if (!std::isfinite(charges[a]))
            throw std::runtime_error("DFTB0: non-finite Mulliken charge");
    }
    if (want_forces)
        cluster_forces(images, elements, active);
}

template <class Element>
void DFTB0::Workspace::cluster_forces(const internal::DftbImages& images, const std::vector<const Element*>& elements,
                                      int active)
{
    constexpr bool mio = std::is_same_v<Element, DftbElementRow>;
    constexpr double to_ev_angstrom = mio ? 1. : units::kHartreePerBohrInEvPerAngstrom;
    // Recycle S for shift*P - W = 2 D D^T, D_i = sqrt(shift - eps_i) C_i.
    // The highest occupied energy bounds every weight even for mixed signs.
    const double shift = active ? spectrum(active - 1) : 0.;
    for (int i = 0; i < active; ++i)
    {
        const double scale = std::sqrt(shift - spectrum(i));
        for (int j = 0; j < n_ao; ++j)
            H0(j, i) *= scale;
    }
    linalg::internal::syrk_lower('N', n_ao, active, 2., H0.data(), n_ao, 0., S.data(), n_ao);
    for (auto& row : rows)
        std::ranges::fill(row.forces, std::array<double, 3>{});
#ifdef _OPENMP
    const int workers = std::min(static_cast<int>(rows.size()), omp_get_max_threads());
#pragma omp parallel for schedule(static, 1) num_threads(workers) if (workers > 1)
#endif
    for (int a = 0; a < n_at; ++a)
    { // NOLINT(openmp-exception-escape): validated pairs and preallocated scratch
#ifdef _OPENMP
        const int thread = omp_get_thread_num();
#else
        constexpr int thread = 0;
#endif
        auto& row = rows[thread];
        auto& [dh, ds] = derivatives[thread];
        const auto& ea = *elements[a];
        row.bonds<mio>(images, a, [&](int b, const auto& bond) {
            const auto& [r, x, y, z] = bond;
            const auto& eb = *elements[b];
            double slope = 0.;
            bool hopping = false;
            if constexpr (mio)
            {
                const internal::MioSkTable table(ea.z, eb.z);
                slope = table.d_repulsive_dr(r) / r;
                hopping = r < table.cutoff();
                if (hopping)
                    internal::MioSketchPair{ea, eb}.set_block_derivative(x, y, z, r, dh, ds, 0, 0);
            }
            else
            {
                slope = internal::rep_3ob_dr(internal::pair_3ob(ea.z, eb.z), r) / r;
                hopping = r < internal::sk_cutoff_3ob(ea.z, eb.z);
                if (hopping)
                    internal::fill_sk_block_deriv_3ob(ea, eb, ea.z, eb.z, x, y, z, r, dh, ds, 0, 0);
            }
            std::array force{x * slope, y * slope, z * slope};
            if (hopping)
            {
                // d = R_b - R_a. The transpose doubles P dH - W dS.
                for (int j = 0; j < eb.n_ao; ++j)
                {
                    for (int i = 0; i < ea.n_ao; ++i)
                    {
                        const double p = P(ao0[b] + j, ao0[a] + i);
                        const double w = shift * p - S(ao0[b] + j, ao0[a] + i);
                        for (int k = 0; k < 3; ++k)
                            force[k] += 2 * (p * dh[k](i, j) - w * ds[k](i, j));
                    }
                }
            }
            for (int k = 0; k < 3; ++k)
            {
                row.forces[a][k] += force[k];
                row.forces[b][k] -= force[k];
            }
        });
    }
    for (int a = 0; a < n_at; ++a)
    {
        std::array<double, 3> sum{};
        for (const auto& row : rows)
        {
            for (int k = 0; k < 3; ++k)
                sum[k] += row.forces[a][k];
        }
        fx[a] = sum[0] * to_ev_angstrom;
        fy[a] = sum[1] * to_ev_angstrom;
        fz[a] = sum[2] * to_ev_angstrom;
        if (!std::isfinite(fx[a]) || !std::isfinite(fy[a]) || !std::isfinite(fz[a]))
            throw std::runtime_error("DFTB0: non-finite force");
    }
}

DFTB0::DFTB0(DftbBoundary boundary, DftbSkSet sk_set, int charge, double electronic_temperature)
    : sk_set_(sk_set), boundary_(boundary), charge_(charge), electronic_temperature_(electronic_temperature)
{
    if (charge != 0 && boundary == DftbBoundary::lattice)
        throw std::invalid_argument("DFTB0: nonzero charge requires boundary=cluster");
    if (!std::isfinite(electronic_temperature) || electronic_temperature < 0.)
        throw std::invalid_argument("DFTB0: electronic_temperature must be finite and >= 0 K");
    if (sk_set != DftbSkSet::MioSketch && sk_set != DftbSkSet::ThreeOb)
        throw std::invalid_argument("DFTB0: invalid Slater-Koster set");
    if (boundary != DftbBoundary::cluster && boundary != DftbBoundary::lattice)
        throw std::invalid_argument("DFTB0: invalid boundary");
    if (boundary == DftbBoundary::lattice && sk_set == DftbSkSet::ThreeOb && electronic_temperature > 0.)
        throw std::invalid_argument("DFTB0: 3ob Fermi filling requires boundary=cluster");
    if (boundary == DftbBoundary::lattice)
        lattice_rows_ = std::make_unique<LatticeRows>(sk_set);
}

void DFTB0::set_k_points(const ATV::electronic::MonkhorstPack& points)
{
    (void)points.validate();
    if (boundary_ == DftbBoundary::cluster && !points.is_gamma_only())
        throw std::invalid_argument("DFTB0: sampling away from Gamma requires boundary=lattice");
    clear_results_();
    stress_.fill(0.);
    mesh_ = points;
    if (lattice_rows_)
        lattice_rows_->bind(nullptr);
    workspace_.reset();
}

const NeighborConsumer* DFTB0::as_neighbor_consumer() const
{
    if (lattice_rows_)
        return lattice_rows_.get();
    if (sk_set_ == DftbSkSet::ThreeOb || charge_ != 0 || electronic_temperature_ > 0)
        return this;
    return nullptr;
}

AccReal DFTB0::neighbor_cutoff() const
{
    if (lattice_rows_)
        return lattice_rows_->frame_cutoff();
    return as_neighbor_consumer() ? internal::Dftb0Lattice::cutoff(sk_set_) : 0.;
}

units::Conversion DFTB0::cutoff_conversion(const units::UnitSystem& run) const
{
    if (workspace_ && workspace_->lattice)
        return {workspace_->frame_length, run.physical().length()};
    return run.length_from_angstrom;
}

std::span<const GhostField> DFTB0::declare_ghosts() const
{
    if (!as_neighbor_consumer())
        return {};
    static constexpr std::array positions = {GhostField::read_each_step(kAtom_x, "DFTB0"),
                                             GhostField::read_each_step(kAtom_y, "DFTB0"),
                                             GhostField::read_each_step(kAtom_z, "DFTB0")};
    return positions;
}

std::span<const double> DFTB0::last_occupations() const
{
    if (!workspace_ || !std::isfinite(last_energy()))
        return {};
    if (workspace_->lattice && workspace_->lattice->filling())
        return workspace_->lattice->filling()->occupations();
    return workspace_->filling ? workspace_->filling->occupations() : workspace_->integer_occupations;
}

double DFTB0::last_electron_count() const
{
    if (last_occupations().empty())
        return 0.;
    if (workspace_->lattice && workspace_->lattice->filling())
        return workspace_->lattice->filling()->electron_count();
    if (workspace_->filling)
    {
        const auto occ = last_occupations();
        return std::accumulate(occ.begin(), occ.end(), 0.);
    }
    return workspace_->electrons;
}

double DFTB0::last_entropy() const
{
    if (last_occupations().empty())
        return 0.;
    if (workspace_->lattice && workspace_->lattice->filling())
        return workspace_->lattice->filling()->entropy();
    return workspace_->filling ? workspace_->filling->entropy() : 0.;
}

double DFTB0::last_internal_energy() const
{
    return workspace_ && std::isfinite(last_energy()) ? in_frame_units_(workspace_->energy) : last_energy();
}

std::vector<std::vector<double>> DFTB0::last_eigenvalues() const
{
    if (!workspace_ || !std::isfinite(last_energy()))
        return {};
    std::vector<std::vector<double>> bands;
    if (workspace_->lattice)
    {
        bands = workspace_->lattice->bands();
    }
    else
    {
        const auto& eps = workspace_->orbitals ? workspace_->spectrum : workspace_->eigen->eigenvalues();
        bands.emplace_back(eps.begin(), eps.end());
    }
    for (auto& row : bands)
    {
        for (double& e : row)
            e = in_frame_units_(sk_set_ == DftbSkSet::ThreeOb ? e * units::kHartreeInEv : e);
    }
    return bands;
}

DFTB0::~DFTB0() = default;
DFTB0::DFTB0(DFTB0&&) noexcept = default;
DFTB0& DFTB0::operator=(DFTB0&&) noexcept = default;

void DFTB0::prepare_(const Frame& frame, bool allow_resize)
{
    if (!workspace_ || frame.nlocal() != workspace_->n_at ||
        workspace_->update_basis(frame, *this) != workspace_->electrons || workspace_->ao0.back() != workspace_->n_ao)
    {
        if (!allow_resize)
            throw std::invalid_argument("DFTB0: basis dimensions changed, rebuild the driver before launch");
        workspace_ = std::make_unique<Workspace>(frame, *this);
        if (lattice_rows_)
            lattice_rows_->bind(workspace_.get());
    }
    if (!as_neighbor_consumer())
        return;
    if (workspace_->lattice && (!(frame.box.volume() > 0) || !std::isfinite(frame.box.volume()) ||
                                frame.box.periodic() != std::array{true, true, true}))
        throw std::invalid_argument("DFTB0: lattice requires a three-dimensional periodic cell");
    for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        const auto values = frame.span(key);
        for (int a = 0; a < frame.nlocal(); ++a)
        {
            if (!std::isfinite(values[a]))
                throw std::invalid_argument("DFTB0: non-finite position");
        }
    }
    if (!workspace_->lattice)
        return;
    const auto native = units::PhysicalUnits::from_style("electronic");
    const auto run = units::has_frame_units(frame) ? units::PhysicalUnits::from_style(units::frame_profile(frame),
                                                                                      units::reduced_reference(frame))
                                                   : native;
    workspace_->frame_length = run.length();
    workspace_->force_scale = units::convert(1., native.force(), run.force());
    workspace_->charge_scale = units::convert(1., native.charge(), run.charge());
}

void DFTB0::build(const BuildContext& ctx)
{
    clear_results_();
    stress_.fill(0.);
    prepare_(ctx.frame, /*allow_resize=*/true);
    mutable_charges_().reserve(workspace_->n_at);
    if (lattice_rows_)
        lattice_rows_->prepare_neighbor_cell(ctx.frame);
}

void DFTB0::evaluate_(const Frame& frame, bool want_forces, bool stress, const LaunchContext* run)
{
    clear_results_();
    stress_.fill(0.);
    if (stress && boundary_ == DftbBoundary::cluster)
        throw std::invalid_argument("DFTB0: stress requires boundary=lattice");
    if (boundary_ == DftbBoundary::cluster && units::needs_conversion(frame, "electronic"))
    {
        auto native = units::convert(frame, "electronic");
        evaluate_(native, want_forces);
        accept_results_(frame);
        return;
    }
    prepare_(frame, run == nullptr);
    auto& work = *workspace_;
    if (as_neighbor_consumer())
    {
        const double length = units::convert(1., work.frame_length, Workspace::angstrom);
        auto solve = [&](const LaunchContext& ctx) {
            if (!work.lattice)
            {
                // Positions are in Å even if the driver published its list in another unit.
                const auto* parent = ctx.runtime.exec.inherited_units;
                const double reach = run ? cutoff_conversion(parent ? *parent : ctx.runtime.units)(neighbor_cutoff())
                                         : neighbor_cutoff();
                const internal::DftbImages images(ctx, reach);
                if (sk_set_ == DftbSkSet::ThreeOb)
                {
                    work.solve_cluster(images, work.threeob, want_forces);
                }
                else
                {
                    work.solve_cluster(images, work.el, want_forces);
                }
                return;
            }
            work.energy = work.lattice->solve(ctx, length, neighbor_cutoff(), want_forces || stress, work.charges,
                                              work.fx, work.fy, work.fz);
        };
        if (run)
        {
            solve(*run);
        }
        else
        {
            FramePairs pairs(frame, neighbor_cutoff(), NeighborListMode::Full);
            const auto ctx = pairs.context();
            if (work.lattice)
                work.lattice->reserve(frame, neighbor_cutoff(), ctx.runtime.md.full_pair_list);
            solve(ctx);
        }
        if (stress)
        {
            const double scale = internal::pressure_per_ev_a3(frame) / (frame.box.volume() * length * length * length);
            for (std::size_t k = 0; k < stress_.size(); ++k)
                stress_[k] = work.lattice->virial()[k] * scale;
        }
    }
    else
    {
        work.solve(frame, want_forces);
    }
    double ts = work.filling ? work.filling->ts_eh() * units::kHartreeInEv : 0.;
    if (work.lattice && work.lattice->filling())
        ts = work.lattice->filling()->width() * work.lattice->filling()->entropy();
    set_energy_ev_(work.energy - ts);
    mutable_charges_() = workspace_->charges;
    accept_results_(frame);
}

void DFTB0::publish_(Frame& frame, bool want_forces, bool accumulate, bool stress) const
{
    auto q = frame.span(kAtom_charge);
    auto fx = frame.span(kAtom_fx);
    auto fy = frame.span(kAtom_fy);
    auto fz = frame.span(kAtom_fz);
    for (int a = 0; a < workspace_->n_at; ++a)
    {
        q[a] = workspace_->charge_scale * last_charges()[static_cast<std::size_t>(a)];
        if (want_forces)
        {
            fx[a] = (accumulate ? fx[a] : 0.0) + workspace_->force_scale * workspace_->fx[a];
            fy[a] = (accumulate ? fy[a] : 0.0) + workspace_->force_scale * workspace_->fy[a];
            fz[a] = (accumulate ? fz[a] : 0.0) + workspace_->force_scale * workspace_->fz[a];
        }
    }
    if (stress)
    {
        auto& virial = frame.meta.get(kStress);
        for (std::size_t k = 0; k < stress_.size(); ++k)
            virial[k] = (accumulate ? virial[k] : 0.) + in_frame_units_(workspace_->lattice->virial()[k]);
    }
    frame.meta.get(kEnergy) = (accumulate ? frame.meta.get(kEnergy) : 0.0) + last_energy();
    frame.meta.get(kEnergyElectronic) = (accumulate ? frame.meta.get(kEnergyElectronic) : 0.0) + last_energy();
}

ATV::electronic::EnergyResult DFTB0::calc_energy(const Frame& frame)
{
    evaluate_(frame, false);
    return result_();
}

ATV::electronic::EnergyResult DFTB0::calc_energy(Frame& frame)
{
    if (boundary_ == DftbBoundary::cluster && units::needs_conversion(frame, "electronic"))
    {
        units::evaluate_in(frame, "electronic", [&](Frame& native) { calc_energy(native); });
        accept_results_(frame);
        return result_();
    }
    evaluate_(frame, false);
    publish_(frame, false, false);
    return result_();
}

void DFTB0::calc_forces(Frame& frame)
{
    if (boundary_ == DftbBoundary::cluster && units::needs_conversion(frame, "electronic"))
    {
        units::evaluate_in(frame, "electronic", [&](Frame& native) { calc_forces(native); });
        accept_results_(frame);
        return;
    }
    evaluate_(frame, true);
    publish_(frame, true, false);
}

std::array<double, 6> DFTB0::calc_stress(Frame& frame)
{
    evaluate_(frame, false, true);
    publish_(frame, false, false, true);
    return stress_;
}

void DFTB0::prepare(const BuildContext& qm_ctx)
{
    build(qm_ctx);
    if (as_neighbor_consumer())
        workspace_->qm = std::make_unique<Workspace::QmPairs>(qm_ctx.frame, neighbor_cutoff());
}

void DFTB0::evaluate(const LaunchContext& qm_ctx)
{
    if (!as_neighbor_consumer())
    {
        launch(qm_ctx);
        return;
    }

    const auto& frame = qm_ctx.frame;
    if (!workspace_ || !workspace_->qm || frame.nlocal() != workspace_->n_at)
        throw std::invalid_argument("DFTB0: prepare the QM model before evaluation");
    if (lattice_rows_)
        lattice_rows_->prepare_neighbor_cell(frame);
    auto& model = *workspace_->qm;
    const auto local = model.pairs.context();
    local.frame.box = frame.box;
    for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
        std::copy_n(frame.span(key).data(), frame.nlocal(), local.frame.span(key).data());
    std::fill_n(local.frame.span(kAtom_image).data(), 3 * frame.nlocal(), ImageInt{0});
    md::wrap_owned(local.frame, frame.nlocal());
    local.runtime.md.comm->borders(local);
    model.neighbor.launch(local);

    // Species and outputs belong to the model frame. Only the shifted rows
    // and their owner indices come from the private list.
    evaluate_(frame, qm_ctx.forces_requested, false, &local);
    publish_(qm_ctx.frame, qm_ctx.forces_requested, false);
}

void DFTB0::launch(const LaunchContext& ctx)
{
    if (boundary_ == DftbBoundary::cluster && units::needs_conversion(ctx.frame, "electronic"))
    {
        units::evaluate_in(ctx.frame, "electronic", [&](Frame& native) {
            std::optional<Runtime::ScopedFrame> binding;
            if (ctx.runtime.exec.runtime)
                binding.emplace(*ctx.runtime.exec.runtime, native);
            launch({ctx.runtime, native, ctx.stage, ctx.step, ctx.forces_requested, ctx.stress_requested});
        });
        accept_results_(ctx.frame);
        return;
    }

    const bool stress = ctx.stress_requested && boundary_ == DftbBoundary::lattice;
    evaluate_(ctx.frame, ctx.forces_requested, stress, &ctx);
    publish_(ctx.frame, ctx.forces_requested, true, stress);
}

} // namespace ATV::cpu::semiempirical
