/// @file src/cpu/semiempirical/dftb0_lattice.cpp
/// @brief Elstner et al., Phys. Rev. B 58, 7260 (1998), zeroth order with Bloch boundary conditions.
#include "dftb0_lattice.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/electronic/spectrum.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"
#include "atomiverse/cpu/semiempirical/internal/mio_sk_block.h"
#include "dftb2_hamiltonian.h"

namespace ATV::cpu::semiempirical::internal
{
namespace
{
bool real_phases(const cpu::electronic::KPoint& point)
{
    return std::ranges::all_of(point.frac, [](double k) { return k == 0 || std::abs(k) == 0.5; });
}
} // namespace

Dftb0Lattice::RealSolve::RealSolve(std::size_t n, std::size_t slots) : solver(n), h(slots)
{
    eps.resize({n});
    s.resize({n, n});
    p.resize({n, n});
}

// ZHEEVD keeps n reflectors' coefficients and n² tridiagonal eigenvector
// entries in WORK. Leave ZUNMTR room for a 64-column panel instead of
// the minimum one column so it can apply reflectors with level-3 BLAS.
Dftb0Lattice::ComplexSolve::ComplexSolve(std::size_t n, std::size_t slots)
    : h(slots), s(n * n), p(n * n), work(n * n + n + 64 * n), rwork(1 + 5 * n + 2 * n * n), iwork(3 + 5 * n)
{
}

void Dftb0Lattice::ComplexSolve::diagonalize(Complex* matrix, int n, int columns, double* eps)
{
    int info = 0;
    const int type = 1;
    auto* l = reinterpret_cast<double*>(s.data());
    auto* c = reinterpret_cast<double*>(matrix);
    zpotrf_("L", &n, l, &n, &info);
    if (info)
        throw std::runtime_error("DFTB0: overlap is not positive definite");
    zhegst_(&type, "L", &n, c, &n, l, &n, &info);
    if (info)
        throw std::runtime_error("DFTB0: overlap transformation failed");
    const int lw = static_cast<int>(work.size());
    const int lr = static_cast<int>(rwork.size());
    const int li = static_cast<int>(iwork.size());
    zheevd_("V", "L", &n, c, &n, eps, reinterpret_cast<double*>(work.data()), &lw, rwork.data(), &lr, iwork.data(), &li,
            &info);
    if (info)
        throw std::runtime_error("DFTB0: complex diagonalization failed");
    const double one[] = {1, 0};
    ztrsm_("L", "L", "C", "N", &n, &columns, one, l, &n, c, &n);
}

Dftb0Lattice::Dftb0Lattice(const std::vector<const Row*>& elements, const std::vector<const Dftb3obElement*>& threeob,
                           const std::vector<int>& offsets, int electrons, const ATV::electronic::MonkhorstPack& mesh,
                           double width_ev)
    : el_(elements), threeob_(threeob), offsets_(offsets), electrons_(electrons)
{
    const auto n = static_cast<std::size_t>(offsets.back());
    if (1. + 6. * n + 2. * n * n > std::numeric_limits<int>::max())
        throw std::invalid_argument("DFTB0: lattice exceeds dense solver dimensions");
    if (width_ev > 0.)
        filling_.emplace(mesh, offsets.back(), width_ev);
    points_ = filling_ ? filling_->points() : cpu::electronic::sample_kpoints(mesh);
    bands_.resize(points_.size(), std::vector<double>(n));
    // At zero temperature each solve immediately consumes its own orbitals.
    // A shared chemical potential needs all spectra before the first projection.
    const auto slots = filling_ ? points_.size() : 1;
    for (std::size_t k = 0; k < points_.size(); ++k)
    {
        const auto slot = filling_ ? k : 0;
        if (real_phases(points_[k]))
        {
            if (!real_)
                real_ = std::make_unique<RealSolve>(n, slots);
            real_->h[slot].resize({n, n});
        }
        else
        {
            if (!complex_)
                complex_ = std::make_unique<ComplexSolve>(n, slots);
            complex_->h[slot].resize(n * n);
        }
    }
    const auto atoms = offsets_.size() - 1;
    int count = 1;
#ifdef _OPENMP
    count = std::clamp(static_cast<int>(atoms) / 4, 1, omp_get_max_threads());
#endif
    workers_.resize(count);
    for (auto& worker : workers_)
    {
        for (int k = 0; k < 3; ++k)
        {
            // Reuse the first derivative buffers for values. The 3ob writer
            // fills both transposes, so its two sites need distinct offsets.
            const std::size_t side = k == 0 && !threeob_.empty() ? 8 : 4;
            worker.dh[k].resize({side, side});
            worker.ds[k].resize({side, side});
        }
        worker.forces.resize(atoms);
    }
}

double Dftb0Lattice::cutoff(DftbSkSet set)
{
    if (set == DftbSkSet::ThreeOb)
        return DftbImages::bond_cutoff();
    static const double reach = [] {
        double radius = 0;
        for (const auto& pair : basis_data::kMioSkPairs)
        {
            radius = std::max(
                {radius, MioSkTable{pair.za, pair.zb}.cutoff(), pair.rep_cutoff_bohr * units::kBohrInAngstrom});
        }
        return radius;
    }();
    return reach;
}

// For each ordered pair the allowed fractional displacement lies in an
// interval of width 2R/height on each axis. Refresh before force evaluation as the cell changes.
void Dftb0Lattice::reserve(const Frame& frame, double reach, const PairList* snapshot)
{
    std::size_t copies = 1;
    std::size_t translations = 1;
    for (int axis = 0; axis < 3; ++axis)
    {
        const double span = reach / frame.box.face_height(axis);
        copies *= 1 + static_cast<std::size_t>(std::floor(2 * span));
        translations *= 1 + 2 * static_cast<std::size_t>(std::ceil(span));
    }
    const auto atoms = offsets_.size() - 1;
    // At the cutoff, rounding can leave just one direction of an image pair
    // in the snapshot. Each directed entry contributes at most one bond.
    bonds_.reserve(snapshot ? static_cast<std::size_t>(snapshot->total_pairs) : copies * atoms * (atoms + 1) / 2);
    images_.reserve(translations);
    phases_.reserve(translations);
}

bool Dftb0Lattice::representative(int a, int b, const Image& n) { return a < b || (a == b && n > Image{}); }

double Dftb0Lattice::assemble(const LaunchContext& ctx, double length, double frame_cutoff)
{
    const auto& f = ctx.frame;
    const auto& md = ctx.runtime.md;
    const auto* list = md.full_pair_list;
    const double reach = cutoff(threeob_.empty() ? DftbSkSet::MioSketch : DftbSkSet::ThreeOb);
    if (!list || list->inum != f.nlocal() || !(list->cutoff >= frame_cutoff))
        throw std::runtime_error("DFTB0: register a full NeighborList covering the selected table cutoff");
    if (f.nghost() && (!md.image_owner || md.image_owner_rows != f.n_total()))
        throw std::runtime_error("DFTB0: lattice requires local image owners");
    const auto x = f.span(kAtom_x);
    const auto y = f.span(kAtom_y);
    const auto z = f.span(kAtom_z);
    images_.clear();
    bonds_.clear();
    list->for_each_pair([&](int a, int row) {
        if (row < 0 || row >= f.n_total())
            throw std::runtime_error("DFTB0: invalid neighbor row");
        const int b = row < f.nlocal() ? row : md.image_owner[row];
        if (b < 0 || b >= f.nlocal())
            throw std::runtime_error("DFTB0: invalid image owner");
        if (a > b)
            return;
        const Vector d = {(x[row] - x[a]) * length, (y[row] - y[a]) * length, (z[row] - z[a]) * length};
        const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        if (r > reach)
            return;
        const auto t = f.box.to_fractional({x[row] - x[b], y[row] - y[b], z[row] - z[b]});
        Image n{};
        for (int k = 0; k < 3; ++k)
            n[k] = static_cast<int>(std::round(t[k]));
        if (!representative(a, b, n))
            return;
        if (!(r > 1e-12))
            throw std::invalid_argument("DFTB0: coincident atoms");
        const auto it = std::ranges::find(images_, n);
        const auto pos = static_cast<std::size_t>(it - images_.begin());
        if (bonds_.size() == bonds_.capacity() || (it == images_.end() && images_.size() == images_.capacity()))
            throw std::length_error("DFTB0: prepare the neighbor cell after deformation before launch");
        if (it == images_.end())
            images_.push_back(n);
        bonds_.push_back({a, b, pos, d, r, {}, {}, {}, {}});
    });
    phases_.resize(images_.size());
    double rep = 0;
#ifdef _OPENMP
    const int team = static_cast<int>(workers_.size());
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1) reduction(+ : rep)
#endif
    for (auto& bond : bonds_)
    { // NOLINT(openmp-exception-escape): all ordered pairs of supported elements have tables
#ifdef _OPENMP
        auto& worker = workers_[omp_get_thread_num()];
#else
        auto& worker = workers_.front();
#endif
        auto& h = worker.dh[0];
        auto& s = worker.ds[0];
        const auto& d = bond.d;
        if (!threeob_.empty())
        {
            const auto& ea = *threeob_[bond.a];
            const auto& eb = *threeob_[bond.b];
            constexpr double scale = units::kAngstromInBohr;
            const double r = bond.r * scale;
            rep += rep_3ob(pair_3ob(ea.z, eb.z), r);
            if (r >= sk_cutoff_3ob(ea.z, eb.z))
                continue;
            fill_sk_block_3ob(ea, eb, ea.z, eb.z, d[0] * scale, d[1] * scale, d[2] * scale, r, h, s, 0, 4);
            for (int j = 0; j < eb.n_ao; ++j)
            {
                for (int i = 0; i < ea.n_ao; ++i)
                {
                    bond.h[i + 4 * j] = h(i, 4 + j);
                    bond.s[i + 4 * j] = s(i, 4 + j);
                }
            }
            continue;
        }
        const auto& ea = *el_[bond.a];
        const auto& eb = *el_[bond.b];
        h.fill(0);
        s.fill(0);
        MioSketchPair{ea, eb}.add_block(d[0], d[1], d[2], bond.r, h, s, 0, 0);
        std::copy_n(h.data(), 16, bond.h.begin());
        std::copy_n(s.data(), 16, bond.s.begin());
        rep += MioSkTable{ea.z, eb.z}.repulsive(bond.r);
    }
    return rep;
}

void Dftb0Lattice::set_phases(std::size_t ik)
{
    const auto& point = points_[ik];
    for (std::size_t i = 0; i < images_.size(); ++i)
    {
        const auto& t = images_[i];
        phases_[i] = dftb2::bloch_phase(point.frac, t[0], t[1], t[2]);
    }
}

// Hold one triangle of one k point. For a<b the lower block is BA,
// hence phase* in assembly and phase in the inverse density transform.
// A self image contributes both orientations inside the diagonal block.
template <class T>
void Dftb0Lattice::unpack(T* h, T* s)
{
    const int n = offsets_.back();
    std::fill_n(h, n * n, T{});
    std::fill_n(s, n * n, T{});
    for (std::size_t a = 0; a + 1 < offsets_.size(); ++a)
    {
        const double es = threeob_.empty() ? el_[a]->e_s : threeob_[a]->e_s;
        const double ep = threeob_.empty() ? el_[a]->e_p : threeob_[a]->e_p;
        for (int i = offsets_[a]; i < offsets_[a + 1]; ++i)
        {
            h[static_cast<std::ptrdiff_t>(i) * (n + 1)] = i == offsets_[a] ? es : ep;
            s[static_cast<std::ptrdiff_t>(i) * (n + 1)] = 1;
        }
    }
    for (const auto& bond : bonds_)
    {
        const int a = bond.a;
        const int b = bond.b;
        const auto phase = phases_[bond.translation];
        T forward;
        T reverse;
        if constexpr (std::is_same_v<T, double>)
        {
            forward = reverse = std::copysign(1., phase.real());
        }
        else
        {
            forward = phase;
            reverse = std::conj(phase);
        }
        for (int i = 0; i < offsets_[a + 1] - offsets_[a]; ++i)
        {
            for (int j = 0; j < offsets_[b + 1] - offsets_[b]; ++j)
            {
                const int row = offsets_[a] + i;
                const int col = offsets_[b] + j;
                const int m = i + 4 * j;
                if (col >= row)
                {
                    h[col + n * row] += reverse * bond.h[m];
                    s[col + n * row] += reverse * bond.s[m];
                }
                if (row >= col)
                {
                    h[row + n * col] += forward * bond.h[m];
                    s[row + n * col] += forward * bond.s[m];
                }
            }
        }
    }
}
template <class T>
void Dftb0Lattice::project(std::size_t ik, T* h, T* s, T* p, bool derivatives, std::vector<double>& charges)
{
    const int n = offsets_.back();
    const auto& point = points_[ik];
    const auto& eps = bands_[ik];
    const int active = filling_ ? filling_->active_columns(ik) : electrons_ / 2;
    if (active == 0)
        return;
    if (filling_)
    {
        const auto scales = filling_->column_scales(ik);
        for (int i = 0; i < active; ++i)
        {
            for (int j = 0; j < n; ++j)
                h[j + n * i] *= scales[i];
        }
    }

    // P = 2 w C C†. Recycle the Cholesky buffer for cP-W = 2 w D D†,
    // D_i = sqrt(c-eps_i) C_i. This permits a rank-k update for either sign of eps.
    const double weight = 2 * point.weight;
    auto density = [&](T* out) {
        if constexpr (std::is_same_v<T, double>)
        {
            linalg::internal::syrk_lower('N', n, active, weight, h, n, 0., out, n);
        }
        else
        {
            constexpr double zero = 0;
            zherk_("L", "N", &n, &active, &weight, reinterpret_cast<double*>(h), &n, &zero,
                   reinterpret_cast<double*>(out), &n);
        }
    };
    density(p);
    const double shift = eps[active - 1];
    if (derivatives)
    {
        for (int i = 0; i < active; ++i)
        {
            const double scale = std::sqrt(shift - eps[i]);
            for (int j = 0; j < n; ++j)
                h[j + n * i] *= scale;
        }
        density(s);
    }
    for (std::size_t a = 0; a + 1 < offsets_.size(); ++a)
    {
        for (int i = offsets_[a]; i < offsets_[a + 1]; ++i)
            charges[a] -= std::real(p[static_cast<std::ptrdiff_t>(i) * (n + 1)]);
    }
    for (auto& bond : bonds_)
    {
        const auto phase = phases_[bond.translation];
        const int a = bond.a;
        const int b = bond.b;
        for (int i = 0; i < offsets_[a + 1] - offsets_[a]; ++i)
        {
            for (int j = 0; j < offsets_[b + 1] - offsets_[b]; ++j)
            {
                const int row = offsets_[a] + i;
                const int col = offsets_[b] + j;
                const int m = i + 4 * j;
                const double population = image_density(p, n, row, col, phase);
                bond.p[m] += population;
                if (derivatives)
                    bond.w[m] += shift * population - image_density(s, n, row, col, phase);
            }
        }
    }
}

// At fixed fractional k, the phase is strain independent. Symmetrize
// -g (x) d for tensor shear. Self images carry virial even though F cancels.
void Dftb0Lattice::add_virial(Tensor& virial, const Vector& g, const Vector& d)
{
    for (int k = 0; k < 3; ++k)
        virial[k] -= g[k] * d[k];
    virial[3] -= 0.5 * (g[0] * d[1] + g[1] * d[0]);
    virial[4] -= 0.5 * (g[0] * d[2] + g[2] * d[0]);
    virial[5] -= 0.5 * (g[1] * d[2] + g[2] * d[1]);
}

void Dftb0Lattice::differentiate(std::vector<double>& fx, std::vector<double>& fy, std::vector<double>& fz)
{
    for (auto& worker : workers_)
    {
        std::ranges::fill(worker.forces, Vector{});
        worker.virial.fill(0.);
    }
#ifdef _OPENMP
    const int team = static_cast<int>(workers_.size());
#pragma omp parallel for num_threads(team) schedule(static) if (team > 1)
#endif
    for (const auto& bond : bonds_)
    { // NOLINT(openmp-exception-escape): species and bond lengths were checked before assembly
#ifdef _OPENMP
        auto& worker = workers_[omp_get_thread_num()];
#else
        auto& worker = workers_.front();
#endif
        const auto& d = bond.d;
        const int a = bond.a;
        const int b = bond.b;
        double radial = 0.;
        bool hopping = true;
        if (threeob_.empty())
        {
            const auto& ea = *el_[a];
            const auto& eb = *el_[b];
            MioSketchPair{ea, eb}.set_block_derivative(d[0], d[1], d[2], bond.r, worker.dh, worker.ds, 0, 0);
            radial = MioSkTable{ea.z, eb.z}.d_repulsive_dr(bond.r);
        }
        else
        {
            const auto& ea = *threeob_[a];
            const auto& eb = *threeob_[b];
            constexpr double scale = units::kAngstromInBohr;
            const double r = bond.r * scale;
            radial = rep_3ob_dr(pair_3ob(ea.z, eb.z), r);
            hopping = r < sk_cutoff_3ob(ea.z, eb.z);
            if (hopping)
            {
                fill_sk_block_deriv_3ob(ea, eb, ea.z, eb.z, d[0] * scale, d[1] * scale, d[2] * scale, r, worker.dh,
                                        worker.ds, 0, 0);
            }
        }
        const double slope = radial / bond.r;
        Vector g{d[0] * slope, d[1] * slope, d[2] * slope};
        if (hopping)
        {
            for (int i = 0; i < offsets_[a + 1] - offsets_[a]; ++i)
            {
                for (int j = 0; j < offsets_[b + 1] - offsets_[b]; ++j)
                {
                    const int m = i + 4 * j;
                    for (int k = 0; k < 3; ++k)
                        g[k] += 2 * (bond.p[m] * worker.dh[k](i, j) - bond.w[m] * worker.ds[k](i, j));
                }
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            if (!threeob_.empty())
                g[k] *= units::kHartreePerBohrInEvPerAngstrom;
            if (a != b)
            {
                worker.forces[a][k] += g[k];
                worker.forces[b][k] -= g[k];
            }
        }
        add_virial(worker.virial, g, d);
    }
    std::ranges::fill(fx, 0.);
    std::ranges::fill(fy, 0.);
    std::ranges::fill(fz, 0.);
    virial_.fill(0.);
    for (const auto& worker : workers_)
    {
        for (std::size_t a = 0; a + 1 < offsets_.size(); ++a)
        {
            fx[a] += worker.forces[a][0];
            fy[a] += worker.forces[a][1];
            fz[a] += worker.forces[a][2];
        }
        for (std::size_t k = 0; k < virial_.size(); ++k)
            virial_[k] += worker.virial[k];
    }
}

double Dftb0Lattice::solve(const LaunchContext& ctx, double length, double frame_cutoff, bool derivatives,
                           std::vector<double>& charges, std::vector<double>& fx, std::vector<double>& fy,
                           std::vector<double>& fz)
{
    long double energy = assemble(ctx, length, frame_cutoff);
    for (std::size_t a = 0; a + 1 < offsets_.size(); ++a)
        charges[a] = threeob_.empty() ? el_[a]->n_val : threeob_[a]->n_val;
    const int n = offsets_.back();
    const int columns = filling_ ? n : electrons_ / 2;
    auto project_point = [&](std::size_t ik) {
        const auto slot = filling_ ? ik : 0;
        if (real_phases(points_[ik]))
        {
            project(ik, real_->h[slot].data(), real_->s.data(), real_->p.data(), derivatives, charges);
        }
        else
        {
            project(ik, complex_->h[slot].data(), complex_->s.data(), complex_->p.data(), derivatives, charges);
        }
    };
    for (std::size_t ik = 0; ik < points_.size(); ++ik)
    {
        set_phases(ik);
        const auto slot = filling_ ? ik : 0;
        auto& eps = bands_[ik];
        if (real_phases(points_[ik]))
        {
            auto& h = real_->h[slot];
            unpack(h.data(), real_->s.data());
            real_->solver.factor(real_->s);
            real_->solver.diagonalize(h, real_->eps, [columns](const auto&) { return columns; });
            real_->solver.backtransform(h, columns);
            std::copy_n(real_->eps.data(), n, eps.begin());
        }
        else
        {
            auto* h = complex_->h[slot].data();
            unpack(h, complex_->s.data());
            complex_->diagonalize(h, n, columns, eps.data());
        }
        if (filling_)
        {
            // The Fermi width is in eV. Keep the original 3ob levels in
            // Hartree for the energy-weighted density and reuse solver scratch.
            if (threeob_.empty())
            {
                filling_->set_spectrum(ik, eps);
            }
            else
            {
                auto* ev = real_ ? real_->eps.data() : complex_->rwork.data();
                std::ranges::transform(eps, ev, [](double e) { return e * units::kHartreeInEv; });
                filling_->set_spectrum(ik, {ev, eps.size()});
            }
        }
        else
        {
            project_point(ik);
            energy += 2 * points_[ik].weight * std::accumulate(eps.begin(), eps.begin() + columns, 0.L);
        }
    }
    // H, W, the band spectrum and repulsion stay in table units until publication.
    const double ev = threeob_.empty() ? 1. : units::kHartreeInEv;
    if (filling_)
    {
        filling_->fill(0.5 * electrons_);
        energy += filling_->band_energy() / ev;
        for (std::size_t ik = 0; ik < points_.size(); ++ik)
        {
            set_phases(ik);
            project_point(ik);
        }
    }
    else
    {
        cpu::electronic::BandEdges edges;
        edges.scan(bands_, columns);
        if (!(edges.gap() * ev > 1e-8 * units::kHartreeInEv))
            throw std::runtime_error("DFTB0: integer filling requires a global insulating gap");
    }
    for (const auto& bond : bonds_)
    {
        const double pop = std::inner_product(bond.p.begin(), bond.p.end(), bond.s.begin(), 0.);
        charges[bond.a] -= pop;
        charges[bond.b] -= pop;
    }
    if (derivatives)
        differentiate(fx, fy, fz);
    const auto finite = [](double x) { return std::isfinite(x); };
    if (!std::isfinite(energy) || !std::ranges::all_of(charges, finite) ||
        (derivatives && (!std::ranges::all_of(fx, finite) || !std::ranges::all_of(fy, finite) ||
                         !std::ranges::all_of(fz, finite) || !std::ranges::all_of(virial_, finite))))
        throw std::runtime_error("DFTB0: nonfinite lattice result");
    return static_cast<double>(energy) * ev;
}
} // namespace ATV::cpu::semiempirical::internal
