/// @file src/cpu/gpw/internal/kpoints.cpp
/// @brief Monkhorst-Pack k-point machinery for the GPW RKS SCF (see header).

#include "atomiverse/cpu/gpw/internal/kpoints.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <exception>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

#include <xtensor/containers/xtensor.hpp>
#include <xtensor/generators/xbuilder.hpp>
#include <xtensor/misc/xcomplex.hpp>

#include "atomiverse/cpu/device/chunked_range.h"
#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/gpw/internal/gth_integrals.h" // Prim, gth_projector_overlap
#include "atomiverse/cpu/gpw/internal/one_electron.h"  // prim_overlap, prim_kinetic
#include "atomiverse/cpu/gpw/internal/periodic.h"
#include "atomiverse/cpu/gpw/internal/product_collint.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h" // c_mul, c_dagger_mul (zgemm)

#include <omp.h>

namespace ATV::cpu::gpw::internal
{

namespace
{

using Cplx = std::complex<double>;

// A complex AO tile and its real counterpart occupy 24 KiB together.
// Keep the complex tile hot while streaming the image cells in order.
constexpr std::size_t kBlochTile = 1024;

constexpr double kTwoPi = 6.283185307179586476925286766559;

/// Lattice images within the half-counts and their Bloch phases e^{2πi κ·t}.
struct BlochImages
{
    std::vector<LatticeImage> images;
    std::vector<std::vector<Cplx>> phases; ///< [k][image].

    BlochImages(std::span<const electronic::KPoint> kpts, const int m[3], const double L[3])
        : images(lattice_images(m, L)), phases(kpts.size())
    {
        for (std::size_t ik = 0; ik < kpts.size(); ++ik)
        {
            const auto axis = [&](int d, int t) {
                const double arg = kTwoPi * kpts[ik].frac[d] * t;
                return Cplx(std::cos(arg), std::sin(arg));
            };
            phases[ik].reserve(images.size());
            for (const auto& [t, shift] : images)
                phases[ik].push_back(axis(0, t[0]) * axis(1, t[1]) * axis(2, t[2]));
        }
    }
};
void check_link_arguments(const std::vector<GridBasisFunction>& basis, const std::vector<double>& radii,
                          const double L[3], const int m[3], double screen)
{
    if (radii.size() != basis.size())
        throw std::invalid_argument("Fourier overlap: basis/radius shape mismatch");
    if (!(screen >= 0.0) || !std::isfinite(screen))
        throw std::invalid_argument("Fourier overlap: screen must be finite and nonnegative");
    for (int d = 0; d < 3; ++d)
    {
        if (!(L[d] > 0.0) || !std::isfinite(L[d]) || m[d] < 0)
            throw std::invalid_argument("Fourier overlap: invalid periodic cell/image extent");
    }
    for (const double radius : radii)
    {
        if (!(radius >= 0.0) || !std::isfinite(radius))
            throw std::invalid_argument("Fourier overlap: radius must be finite and nonnegative");
    }
}

/// Indices of the links with equal momentum, which share their integrals.
std::vector<std::vector<std::size_t>> links_by_momentum(std::span<const FourierOverlapLink> links)
{
    std::vector<std::vector<std::size_t>> groups;
    for (std::size_t link = 0; link < links.size(); ++link)
    {
        for (int d = 0; d < 3; ++d)
        {
            if (!std::isfinite(links[link].ket_frac[d]) || !std::isfinite(links[link].q_bohr[d]))
                throw std::invalid_argument("Fourier overlap: link vectors must be finite");
        }
        std::size_t group = 0;
        for (; group < groups.size(); ++group)
        {
            if (links[link].q_bohr == links[groups[group][0]].q_bohr)
                break;
        }
        if (group == groups.size())
            groups.emplace_back();
        groups[group].push_back(link);
    }
    return groups;
}

/// Overlap of a function with an image of another and a plane wave.
Cplx shifted_overlap_fourier(const GridBasisFunction& a, const GridBasisFunction& b, const std::array<double, 3>& T,
                             const std::array<double, 3>& q_bohr)
{
    Cplx sum{0.0, 0.0};
    for (const auto& pa : a)
    {
        for (const auto& pb : b)
        {
            GridPrimitive shifted = pb;
            for (int d = 0; d < 3; ++d)
                shifted.center[d] += T[d];
            sum += prim_overlap_fourier(pa, shifted, q_bohr.data());
        }
    }
    return sum;
}
} // namespace

std::vector<std::vector<std::complex<double>>> build_fourier_overlap_links(const std::vector<GridBasisFunction>& basis,
                                                                           const std::vector<double>& radii,
                                                                           const double L[3], const int m[3],
                                                                           double screen,
                                                                           std::span<const FourierOverlapLink> links)
{
    const int nb = static_cast<int>(basis.size());
    check_link_arguments(basis, radii, L, m, screen);
    const std::vector<std::vector<std::size_t>> groups = links_by_momentum(links);
    // The phase does not depend on the Gaussian pair.
    const std::vector<LatticeImage> images = lattice_images(m, L);
    std::vector<std::vector<Cplx>> phases(links.size());
    for (std::size_t link = 0; link < links.size(); ++link)
    {
        const auto& k = links[link].ket_frac;
        phases[link].reserve(images.size());
        for (const auto& [t, shift] : images)
        {
            const double arg = kTwoPi * (k[0] * t[0] + k[1] * t[1] + k[2] * t[2]);
            phases[link].emplace_back(std::cos(arg), std::sin(arg));
        }
    }
    std::vector<std::vector<Cplx>> operators(links.size(), std::vector<Cplx>(static_cast<std::size_t>(nb) * nb));
    const int n_groups = static_cast<int>(groups.size());
    std::vector<std::exception_ptr> row_errors(static_cast<std::size_t>(n_groups) * nb);
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
    for (int group = 0; group < n_groups; ++group)
    {
        for (int i = 0; i < nb; ++i)
        {
            try
            {
                const auto& a = basis[static_cast<std::size_t>(i)];
                if (a.empty())
                    continue;
                const auto& group_links = groups[static_cast<std::size_t>(group)];
                const auto& q_bohr = links[group_links[0]].q_bohr;
                for (int j = 0; j < nb; ++j)
                {
                    const auto& b = basis[static_cast<std::size_t>(j)];
                    if (b.empty() || pair_overlap_bound(a, b, L, true) < screen)
                        continue;
                    const double reach = radii[static_cast<std::size_t>(i)] + radii[static_cast<std::size_t>(j)];
                    const double reach2 = reach * reach;
                    const double* ac = a[0].center;
                    const double* bc = b[0].center;
                    const std::size_t element = static_cast<std::size_t>(i) * nb + j;
                    for (std::size_t image = 0; image < images.size(); ++image)
                    {
                        const auto& T = images[image].shift;
                        const double dx = ac[0] - bc[0] - T[0];
                        const double dy = ac[1] - bc[1] - T[1];
                        const double dz = ac[2] - bc[2] - T[2];
                        if (dx * dx + dy * dy + dz * dz > reach2)
                            continue;
                        const Cplx local = shifted_overlap_fourier(a, b, T, q_bohr);
                        for (const std::size_t link : group_links)
                            operators[link][element] += phases[link][image] * local;
                    }
                }
            }
            catch (...)
            {
                row_errors[static_cast<std::size_t>(group) * nb + i] = std::current_exception();
            }
        }
    }
    for (const auto& error : row_errors)
    {
        if (error)
            std::rethrow_exception(error);
    }
    return operators;
}

std::vector<std::vector<Cplx>> build_bloch_cell_phases(std::span<const electronic::KPoint> kpoints,
                                                       std::span<const std::array<int, 3>> cells)
{
    std::vector<std::vector<Cplx>> phases(kpoints.size(), std::vector<Cplx>(cells.size()));
    for (std::size_t k = 0; k < kpoints.size(); ++k)
    {
        const auto& point = kpoints[k];
        for (std::size_t c = 0; c < cells.size(); ++c)
        {
            const auto& t = cells[c];
            const double angle = -kTwoPi * (point.frac[0] * t[0] + point.frac[1] * t[1] + point.frac[2] * t[2]);
            phases[k][c] = Cplx(std::cos(angle), std::sin(angle));
        }
    }
    return phases;
}

std::vector<std::vector<double>> build_bloch_density_stack(const GpwGeometry& geometry,
                                                           std::span<const CplxMatrix> density, std::size_t first_k,
                                                           std::size_t stride)
{
    const auto& kpoints = geometry.kpoints;
    const auto& phases = geometry.bloch_cell_phases;
    if (stride == 0 || density.size() != kpoints.size() || phases.size() != kpoints.size())
        throw std::invalid_argument("GPW Bloch density stack requires the assembled k points");
    const auto nb = static_cast<std::size_t>(geometry.ao.nb());
    std::vector<std::vector<double>> D(geometry.products.cells.size(), std::vector<double>(nb * nb, 0.0));
    for (std::size_t k = first_k; k < kpoints.size(); k += stride)
        accumulate_bloch_density_stack(density[k], kpoints[k].weight, phases[k], D);
    return D;
}

CplxMatrix phase_bloch_potential(int nb, const std::vector<std::vector<double>>& potential,
                                 std::span<const std::complex<double>> phases)
{
    CplxMatrix V = xt::zeros<Cplx>({nb, nb});
#pragma omp parallel for schedule(static) if (V.size() > kBlochTile && (omp_in_parallel() == 0))
    for (std::size_t begin = 0; begin < V.size(); begin += kBlochTile)
    {
        const auto end = std::min(begin + kBlochTile, V.size());
        for (std::size_t c = 0; c < phases.size(); ++c)
        {
            const auto phase = std::conj(phases[c]);
            const auto& Vc = potential[c];
            for (std::size_t e = begin; e < end; ++e)
                V.data()[e] += phase * Vc[e];
        }
    }
    return V;
}

void accumulate_bloch_density_stack(const CplxMatrix& P, double weight, std::span<const std::complex<double>> phases,
                                    std::vector<std::vector<double>>& density_stack)
{
    if (P.shape()[0] != P.shape()[1] || phases.size() != density_stack.size())
        throw std::invalid_argument("Bloch density stack: incompatible shapes");
    for (const auto& cell : density_stack)
    {
        if (cell.size() != P.size())
            throw std::invalid_argument("Bloch density stack: incompatible cell matrix size");
    }
    const auto* values = P.data();
#pragma omp parallel for schedule(static) if (P.size() > kBlochTile && (omp_in_parallel() == 0))
    for (std::size_t begin = 0; begin < P.size(); begin += kBlochTile)
    {
        const auto end = std::min(begin + kBlochTile, P.size());
        for (std::size_t c = 0; c < density_stack.size(); ++c)
        {
            const auto phase = phases[c];
            for (std::size_t e = begin; e < end; ++e)
                density_stack[c][e] += weight * (values[e].real() * phase.real() - values[e].imag() * phase.imag());
        }
    }
}

OrbitalSupport::OrbitalSupport(const std::vector<GridBasisFunction>& basis, double eps_default)
{
    if (eps_default == 0)
        return;
    // Take the outermost shell radius per primitive at the square root of the
    // default threshold.
    for (const auto& bf : basis)
    {
        for (const auto& p : bf)
        {
            auto& r = radii[{p.center[0], p.center[1], p.center[2], p.alpha}];
            r = std::max(r, gaussian_tail_radius(p.coeff, p.alpha, p.l[0] + p.l[1] + p.l[2], std::sqrt(eps_default)));
        }
    }
}
double OrbitalSupport::radius(const GridPrimitive& p) const
{
    return radii.at({p.center[0], p.center[1], p.center[2], p.alpha});
}

namespace
{
/// Overlap and kinetic energy of a function with an image of another, from
/// the primitives whose supports touch.
/// @param r2 Squared distance of the two centers.
void supported_ST_shift(const GridBasisFunction& a, const GridBasisFunction& b, const std::array<double, 3>& T,
                        double r2, const OrbitalSupport& support, double& s_sum, double& t_sum)
{
    for (const auto& u : a)
    {
        for (const auto& v : b)
        {
            const double cutoff = support.radius(u) + support.radius(v);
            if (r2 > cutoff * cutoff)
                continue;
            GridPrimitive shifted = v;
            for (int d = 0; d < 3; ++d)
                shifted.center[d] += T[d];
            double sv = 0.0;
            double tv = 0.0;
            prim_ST(u, shifted, sv, tv);
            s_sum += sv;
            t_sum += tv;
        }
    }
}
} // namespace

void build_overlap_kinetic_k(const std::vector<GridBasisFunction>& basis, const std::vector<double>& radii,
                             const double L[3], const int m[3], double screen,
                             const std::vector<electronic::KPoint>& kpts, std::vector<CplxMatrix>& S_k,
                             std::vector<CplxMatrix>& T_k, double eps_default)
{
    const OrbitalSupport support(basis, eps_default);
    const int nb = static_cast<int>(basis.size());
    const int nk = static_cast<int>(kpts.size());
    S_k.assign(static_cast<std::size_t>(nk), CplxMatrix(xt::zeros<Cplx>({nb, nb})));
    T_k.assign(static_cast<std::size_t>(nk), CplxMatrix(xt::zeros<Cplx>({nb, nb})));
    const BlochImages bloch(kpts, m, L);

    // Upper-triangle pair list for load-balanced OMP (row-parallel left the
    // last rows starved; dynamic pair chunks balance better).
    const long npairs = static_cast<long>(nb) * (static_cast<long>(nb) + 1) / 2;
#pragma omp parallel for schedule(dynamic, 8)
    for (long p = 0; p < npairs; ++p)
    {
        // Decode upper-tri (i,j): p = i*nb - i*(i-1)/2 + (j-i) with j>=i.
        // Solve i from p via quadratic; small-nb linear scan is fine too.
        int i = 0;
        long rem = p;
        long row = nb;
        while (rem >= row)
        {
            rem -= row;
            --row;
            ++i;
        }
        const int j = i + static_cast<int>(rem);
        const GridBasisFunction& a = basis[static_cast<std::size_t>(i)];
        const GridBasisFunction& b = basis[static_cast<std::size_t>(j)];
        if (a.empty() || b.empty())
            continue;
        if (pair_overlap_bound(a, b, L, true) < screen)
            continue;
        const double reach = radii[static_cast<std::size_t>(i)] + radii[static_cast<std::size_t>(j)];
        const double reach2 = reach * reach;
        const double* ac = a[0].center;
        const double* bc = b[0].center;
        std::vector<Cplx> s_acc(static_cast<std::size_t>(nk), Cplx(0, 0));
        std::vector<Cplx> t_acc(static_cast<std::size_t>(nk), Cplx(0, 0));
        for (std::size_t image = 0; image < bloch.images.size(); ++image)
        {
            const auto& T = bloch.images[image].shift;
            const double dx = ac[0] - bc[0] - T[0];
            const double dy = ac[1] - bc[1] - T[1];
            const double dz = ac[2] - bc[2] - T[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > reach2)
                continue;
            double s_im = 0.0;
            double t_im = 0.0;
            if (support.radii.empty())
            {
                contracted_ST_shift(a, b, T.data(), s_im, t_im);
            }
            else
            {
                supported_ST_shift(a, b, T, r2, support, s_im, t_im);
            }
            for (int ik = 0; ik < nk; ++ik)
            {
                const Cplx phase = bloch.phases[ik][image];
                s_acc[ik] += phase * s_im;
                t_acc[ik] += phase * t_im;
            }
        }
        for (int ik = 0; ik < nk; ++ik)
        {
            S_k[ik](i, j) = s_acc[ik];
            T_k[ik](i, j) = t_acc[ik];
            if (j != i)
            {
                S_k[ik](j, i) = std::conj(s_acc[ik]);
                T_k[ik](j, i) = std::conj(t_acc[ik]);
            }
        }
    }
}

namespace
{

struct BlochProjectors
{
    int slots;
    std::vector<int> offsets;
    std::vector<std::vector<Cplx>> overlaps;
    std::vector<char> active;
};

/// Overlaps of the primitives, moved by T, with every projector of an atom.
/// @param reach Range of the projectors [Bohr].
/// @param out One value per slot.
/// @return Whether a value is not zero.
bool project_image(const GridBasisFunction& primitives, const GpwAtom& at, const std::vector<int>& offsets,
                   const std::array<double, 3>& T, double distance2, double reach, const OrbitalSupport& support,
                   std::vector<double>& out)
{
    std::ranges::fill(out, 0.0);
    bool found = false;
    for (const auto& p : primitives)
    {
        if (p.coeff == 0.0)
            continue;
        if (!support.radii.empty())
        {
            const double cutoff = support.radius(p) + reach;
            if (distance2 > cutoff * cutoff)
                continue;
        }
        const Prim g{p.alpha, {p.center[0] + T[0], p.center[1] + T[1], p.center[2] + T[2]}, {p.l[0], p.l[1], p.l[2]}};
        for (std::size_t c = 0; c < at.nonlocal.size(); ++c)
        {
            const auto& ch = at.nonlocal[c];
            for (int slot = 0; slot < (2 * ch.l + 1) * ch.nproj; ++slot)
            {
                const double v =
                    p.coeff * gth_projector_overlap(g, at.pos, ch.l, slot % ch.nproj + 1, ch.r, slot / ch.nproj);
                if (v != 0.0)
                {
                    out[offsets[c] + slot] += v;
                    found = true;
                }
            }
        }
    }
    return found;
}

/// Bloch sums of the projector overlaps of one atom.
/// @param reach_factor Range of a projector in units of its radius.
/// @param derivatives Primitives that replace those of the basis; the images
///        stay those of the basis.
BlochProjectors bloch_projectors(const std::vector<GridBasisFunction>& basis, const std::vector<double>& radii,
                                 const GpwAtom& at, const BlochImages& bloch, double reach_factor,
                                 const OrbitalSupport& support,
                                 const std::vector<std::array<GridBasisFunction, 3>>* derivatives = nullptr,
                                 int axis = 0)
{
    double rmax_ch = 0.0;
    for (const auto& ch : at.nonlocal)
        rmax_ch = std::max(rmax_ch, ch.r);
    const double proj_reach = rmax_ch * reach_factor;
    // Slots run over the channel, m and the projector.
    int nslot = 0;
    std::vector<int> offsets;
    offsets.reserve(at.nonlocal.size());
    for (const auto& ch : at.nonlocal)
    {
        offsets.push_back(nslot);
        nslot += (2 * ch.l + 1) * ch.nproj;
    }
    // One row of slots per basis function.
    std::vector<std::vector<Cplx>> overlaps(bloch.phases.size(), std::vector<Cplx>(basis.size() * nslot, Cplx(0, 0)));
    std::vector<char> active(basis.size(), 0);

#pragma omp parallel for schedule(dynamic, 4)
    for (std::size_t mu = 0; mu < basis.size(); ++mu)
    {
        const auto& bf = basis[mu];
        if (bf.empty())
            continue;
        const auto& primitives = derivatives ? (*derivatives)[mu][axis] : bf;
        const double reach = radii[mu] + proj_reach;
        std::vector<double> values(static_cast<std::size_t>(nslot));
        for (std::size_t image = 0; image < bloch.images.size(); ++image)
        {
            const auto& T = bloch.images[image].shift;
            const double dx = bf[0].center[0] + T[0] - at.pos[0];
            const double dy = bf[0].center[1] + T[1] - at.pos[1];
            const double dz = bf[0].center[2] + T[2] - at.pos[2];
            const double distance2 = dx * dx + dy * dy + dz * dz;
            if (distance2 > reach * reach ||
                !project_image(primitives, at, offsets, T, distance2, proj_reach, support, values))
                continue;
            active[mu] = 1;
            for (std::size_t ik = 0; ik < overlaps.size(); ++ik)
            {
                // The matrix is O_μ h conj(O_ν) with
                // O_μ = Σ_u e^{-iku} <φ_μ(·-u)|p>. The sums here are conj(O),
                // hence the plain phase: conj(O'_μ) h O'_ν is the same matrix.
                // The conjugate phase would give the matrix at -k.
                const Cplx phase = bloch.phases[ik][image];
                Cplx* row = overlaps[ik].data() + mu * nslot;
                for (int slot = 0; slot < nslot; ++slot)
                    row[slot] += phase * values[slot];
            }
        }
    }
    return {nslot, std::move(offsets), std::move(overlaps), std::move(active)};
}

std::vector<Cplx> couple_projectors(const GpwAtom& at, const BlochProjectors& projectors, int ik)
{
    const auto& Ok = projectors.overlaps[static_cast<std::size_t>(ik)];
    const auto& choff = projectors.offsets;
    const auto& any = projectors.active;
    const int nslot = projectors.slots;
    const int nb = static_cast<int>(any.size());
    std::vector<Cplx> hO(Ok.size(), Cplx(0, 0));
    for (int mu = 0; mu < nb; ++mu)
    {
        if (!any[static_cast<std::size_t>(mu)])
            continue;
        const Cplx* src = Ok.data() + static_cast<std::size_t>(mu) * nslot;
        Cplx* dst = hO.data() + static_cast<std::size_t>(mu) * nslot;
        for (std::size_t c = 0; c < at.nonlocal.size(); ++c)
        {
            const auto& ch = at.nonlocal[c];
            const int nm = 2 * ch.l + 1;
            for (int mm = 0; mm < nm; ++mm)
            {
                const int base = choff[c] + mm * ch.nproj;
                for (int p1 = 0; p1 < ch.nproj; ++p1)
                {
                    Cplx s(0, 0);
                    for (int p2 = 0; p2 < ch.nproj; ++p2)
                        s += ch.hij(p1, p2) * src[base + p2];
                    dst[base + p1] = s;
                }
            }
        }
    }
    return hO;
}

} // namespace

namespace
{
struct LocalImages
{
    // Fix the operator in the home cell. Both AOs may have several
    // images overlapping it, including in a small primitive cell.
    struct Image
    {
        Prim gaussian;
        double coeff;
        std::array<int, 3> cell;
    };
    std::vector<std::vector<Image>> images;
    LocalImages(const GpwAtom& atom, const std::vector<GridBasisFunction>& basis, const OrbitalSupport& support,
                const double L[3], double eps,
                const std::vector<std::array<GridBasisFunction, 3>>* derivatives = nullptr, int axis = 0)
        : images(basis.size())
    {
        const double tail = std::sqrt(-2 * std::log(eps)) * atom.rloc;
#pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < images.size(); ++i)
        {
            for (const auto& p : (derivatives ? (*derivatives)[i][axis] : basis[i]))
            {
                const double radius = support.radius(p) + tail;
                int lo[3];
                int hi[3];
                for (int d = 0; d < 3; ++d)
                {
                    const double offset = atom.pos[d] - p.center[d];
                    lo[d] = std::ceil((offset - radius) / L[d]);
                    hi[d] = std::floor((offset + radius) / L[d]);
                }
                for (int x = lo[0]; x <= hi[0]; ++x)
                {
                    for (int y = lo[1]; y <= hi[1]; ++y)
                    {
                        for (int z = lo[2]; z <= hi[2]; ++z)
                        {
                            Image im{{p.alpha, {}, {p.l[0], p.l[1], p.l[2]}}, p.coeff, {x, y, z}};
                            double r2 = 0;
                            for (int d = 0; d < 3; ++d)
                            {
                                im.gaussian.center[d] = p.center[d] + im.cell[d] * L[d];
                                double delta = im.gaussian.center[d] - atom.pos[d];
                                r2 += delta * delta;
                            }
                            if (r2 <= radius * radius)
                                images[i].push_back(im);
                        }
                    }
                }
            }
        }
    }
    static void integrate(const GpwAtom& atom, const std::vector<Image>& bra, const std::vector<Image>& ket,
                          const std::vector<electronic::KPoint>& kpts, std::vector<Cplx>& values)
    {
        std::ranges::fill(values, Cplx{});
        for (const auto& a : bra)
        {
            for (const auto& b : ket)
            {
                const double v =
                    a.coeff * b.coeff * gth_local_sr(a.gaussian, b.gaussian, atom.pos, atom.rloc, atom.cloc);
                for (std::size_t k = 0; k < kpts.size(); ++k)
                {
                    double phase = 0;
                    for (int d = 0; d < 3; ++d)
                        phase += kpts[k].frac[d] * (b.cell[d] - a.cell[d]);
                    values[k] += v * std::polar(1., kTwoPi * phase);
                }
            }
        }
    }
};

/// Orbitals on one center. Within each image shell the polynomial powers
/// vary, but the Gaussian product center and the Bloch phase do not.
class LocalBlock
{
    struct Contribution
    {
        std::size_t orbital;
        double coeff;
    };
    struct Shell
    {
        std::array<int, 3> cell;
        std::vector<Prim> primitives;
        std::vector<Contribution> contributors;
    };

    std::size_t first;
    std::size_t count;
    std::vector<Shell> shells;

  public:
    LocalBlock(const LocalImages& local, std::size_t begin, std::size_t end) : first(begin), count(end - begin)
    {
        for (std::size_t i = begin; i < end; ++i)
        {
            for (const auto& image : local.images[i])
            {
                const auto& g = image.gaussian;
                auto it = std::ranges::find_if(shells, [&](const Shell& shell) {
                    const auto& ref = shell.primitives.front();
                    return shell.cell == image.cell && ref.alpha == g.alpha && std::ranges::equal(ref.center, g.center);
                });
                if (it == shells.end())
                {
                    shells.push_back({image.cell, {}, {}});
                    it = std::prev(shells.end());
                }
                it->primitives.push_back(g);
                it->contributors.push_back({i - begin, image.coeff});
            }
        }
    }

    // Each upper triangular block belongs to one worker. Contract the
    // Cartesian pairs in shell order before adding this atom's contribution.
    void add(const LocalBlock& ket, const GpwAtom& atom, std::span<const electronic::KPoint> kpts,
             std::vector<CplxMatrix>& matrices) const
    {
        const auto size = count * ket.count;
        std::vector<Cplx> values(kpts.size() * size);
        std::vector<double> integrals;
        for (const auto& a : shells)
        {
            for (const auto& b : ket.shells)
            {
                integrals.resize(a.primitives.size() * b.primitives.size());
                gth_local_sr_block(a.primitives, b.primitives, atom.pos, atom.rloc, atom.cloc, integrals);
                std::size_t t = 0;
                for (const auto& u : a.contributors)
                {
                    for (const auto& v : b.contributors)
                        integrals[t++] *= u.coeff * v.coeff;
                }
                for (std::size_t k = 0; k < kpts.size(); ++k)
                {
                    double phase = 0;
                    for (int d = 0; d < 3; ++d)
                        phase += kpts[k].frac[d] * (b.cell[d] - a.cell[d]);
                    const Cplx factor = std::polar(1., kTwoPi * phase);
                    t = 0;
                    for (const auto& u : a.contributors)
                    {
                        auto* row = values.data() + k * size + u.orbital * ket.count;
                        for (const auto& v : b.contributors)
                            row[v.orbital] += integrals[t++] * factor;
                    }
                }
            }
        }
        for (std::size_t k = 0; k < kpts.size(); ++k)
        {
            for (std::size_t i = 0; i < count; ++i)
            {
                for (std::size_t j = first == ket.first ? i : 0; j < ket.count; ++j)
                {
                    const auto value = values[k * size + i * ket.count + j];
                    matrices[k](first + i, ket.first + j) += value;
                    if (first + i != ket.first + j)
                        matrices[k](ket.first + j, first + i) += std::conj(value);
                }
            }
        }
    }
};
} // namespace

void add_local_k(std::vector<CplxMatrix>& matrices, const std::vector<GridBasisFunction>& basis,
                 const std::vector<GpwAtom>& atoms, const double L[3], const std::vector<electronic::KPoint>& kpts,
                 double eps)
{
    const OrbitalSupport support(basis, eps);
    for (const auto& atom : atoms)
    {
        if (atom.cloc.empty())
            continue;
        const LocalImages local(atom, basis, support, L, eps);
        std::vector<LocalBlock> blocks;
        for (std::size_t i = 0; i < basis.size();)
        {
            if (local.images[i].empty())
            {
                ++i;
                continue;
            }
            std::size_t end = i + 1;
            while (end < basis.size() && !basis[end].empty() &&
                   std::ranges::equal(basis[i].front().center, basis[end].front().center))
                ++end;
            blocks.emplace_back(local, i, end);
            i = end;
        }
        // An image-rich block pair can dominate a whole row.
#pragma omp parallel for collapse(2) schedule(dynamic, 4)
        for (std::size_t i = 0; i < blocks.size(); ++i)
        {
            for (std::size_t j = 0; j < blocks.size(); ++j)
            {
                if (i <= j)
                    blocks[i].add(blocks[j], atom, kpts, matrices);
            }
        }
    }
}

void add_local_k_forces(const GpwGeometry& geometry, const std::vector<std::array<GridBasisFunction, 3>>& derivatives,
                        std::span<const int> owner, std::span<const CplxMatrix> density, double eps,
                        std::vector<std::array<double, 3>>& force)
{
    const auto& basis = geometry.ao.basis;
    const auto& kpts = geometry.kpoints;
    const auto* L = geometry.cell.data();
    const OrbitalSupport support(basis, eps);
    for (std::size_t a = 0; a < geometry.atoms.size(); ++a)
    {
        const auto& atom = geometry.atoms[a];
        if (atom.cloc.empty())
            continue;
        const LocalImages local(atom, basis, support, L, eps);
        for (int axis = 0; axis < 3; ++axis)
        {
            const LocalImages deriv(atom, basis, support, L, eps, &derivatives, axis);
            std::vector<double> gradient(basis.size());
#pragma omp parallel for schedule(dynamic)
            for (std::size_t i = 0; i < basis.size(); ++i)
            {
                if (deriv.images[i].empty() || static_cast<std::size_t>(owner[i]) == a)
                    continue;
                std::vector<Cplx> values(kpts.size());
                for (std::size_t j = 0; j < basis.size(); ++j)
                {
                    if (local.images[j].empty())
                        continue;
                    LocalImages::integrate(atom, deriv.images[i], local.images[j], kpts, values);
                    for (std::size_t k = 0; k < kpts.size(); ++k)
                        gradient[i] += 2 * kpts[k].weight * std::real(std::conj(density[k](i, j)) * values[k]);
                }
            }
            for (std::size_t i = 0; i < basis.size(); ++i)
            {
                force[owner[i]][axis] -= gradient[i];
                force[a][axis] += gradient[i];
            }
        }
    }
}

void add_nonlocal_kb_k(std::vector<CplxMatrix>& V_k, const std::vector<GridBasisFunction>& basis,
                       const std::vector<GpwAtom>& atoms, const std::vector<double>& radii, const double L[3],
                       const int mimg[3], double screen, const std::vector<electronic::KPoint>& kpts,
                       double eps_default)
{
    const OrbitalSupport support(basis, eps_default);
    const int nb = static_cast<int>(basis.size());
    const int nk = static_cast<int>(kpts.size());
    const BlochImages bloch(kpts, mimg, L);
    const double proj_eps = std::sqrt(2.0 * std::log(1.0 / screen));

    for (const auto& at : atoms)
    {
        if (at.nonlocal.empty())
            continue;
        const auto projectors = bloch_projectors(basis, radii, at, bloch, proj_eps, support);
        const int nslot = projectors.slots;
        const auto& any = projectors.active;
        for (int ik = 0; ik < nk; ++ik)
        {
            const auto& Ok = projectors.overlaps[static_cast<std::size_t>(ik)];
            const auto hO = couple_projectors(at, projectors, ik);
            CplxMatrix& V = V_k[static_cast<std::size_t>(ik)];
#pragma omp parallel for schedule(static)
            for (int mu = 0; mu < nb; ++mu)
            {
                if (!any[static_cast<std::size_t>(mu)])
                    continue;
                const Cplx* o1 = Ok.data() + static_cast<std::size_t>(mu) * nslot;
                for (int nu = 0; nu < nb; ++nu)
                {
                    if (!any[static_cast<std::size_t>(nu)])
                        continue;
                    const Cplx* h2 = hO.data() + static_cast<std::size_t>(nu) * nslot;
                    Cplx s(0, 0);
                    for (int t = 0; t < nslot; ++t)
                        s += std::conj(o1[t]) * h2[t];
                    V(mu, nu) += s;
                }
            }
        }
    }
}

namespace
{
template <class ConsumeRow>
void projector_force_rows(const GpwGeometry& geometry, const std::vector<std::array<GridBasisFunction, 3>>& derivatives,
                          std::span<const int> owner, double screen, std::size_t nk_density, double eps_default,
                          ConsumeRow consume)
{
    const OrbitalSupport support(geometry.ao.basis, eps_default);
    const auto& ao = geometry.ao;
    // Real Γ geometries have no Bloch grid. Their single phase is unity.
    static const std::vector<electronic::KPoint> gamma{electronic::KPoint{}};
    const auto& kpts = geometry.kpoints.empty() ? gamma : geometry.kpoints;
    if (nk_density != kpts.size())
        throw std::invalid_argument("GPW projector forces require one density per k-point");
    const int nk = static_cast<int>(kpts.size());
    const BlochImages bloch(kpts, ao.mimg, geometry.cell.data());
    const double proj_eps = std::sqrt(2.0 * std::log(1.0 / screen));
    for (std::size_t A = 0; A < geometry.atoms.size(); ++A)
    {
        const auto& at = geometry.atoms[A];
        if (at.nonlocal.empty())
            continue;
        const auto projectors = bloch_projectors(ao.basis, ao.radii, at, bloch, proj_eps, support);
        const auto nslot = static_cast<std::size_t>(projectors.slots);
        std::vector<std::vector<Cplx>> coupled(static_cast<std::size_t>(nk));
        for (int ik = 0; ik < nk; ++ik)
            coupled[static_cast<std::size_t>(ik)] = couple_projectors(at, projectors, ik);
        for (int axis = 0; axis < 3; ++axis)
        {
            // Differentiate exactly the AO images used for the SCF projector.
            const auto deriv = bloch_projectors(ao.basis, ao.radii, at, bloch, proj_eps, support, &derivatives, axis);
            for (int mu = 0; mu < ao.nb(); ++mu)
            {
                const auto u = static_cast<std::size_t>(mu);
                const auto atom = static_cast<std::size_t>(owner[u]);
                if (atom == A || !deriv.active[u])
                    continue;
                consume(atom, A, axis, mu, [&](auto term) {
                    for (std::size_t k = 0; k < kpts.size(); ++k)
                    {
                        const auto* dO = deriv.overlaps[k].data() + u * nslot;
                        for (int nu = 0; nu < ao.nb(); ++nu)
                        {
                            const auto v = static_cast<std::size_t>(nu);
                            if (!projectors.active[v])
                                continue;
                            const auto* hO = coupled[k].data() + v * nslot;
                            Cplx dV = 0;
                            for (std::size_t slot = 0; slot < nslot; ++slot)
                                dV += std::conj(dO[slot]) * hO[slot];
                            term(k, nu, kpts[k].weight, dV);
                        }
                    }
                });
            }
        }
    }
}
} // namespace

template <class Matrix>
void add_nonlocal_kb_k_forces(const GpwGeometry& geometry,
                              const std::vector<std::array<GridBasisFunction, 3>>& derivatives,
                              std::span<const int> owner, std::span<const Matrix> density, double screen,
                              std::vector<std::array<double, 3>>& force, double eps_default)
{
    projector_force_rows(geometry, derivatives, owner, screen, density.size(), eps_default,
                         [&](int atom, int A, int axis, int mu, auto visit) {
                             double gradient = 0;
                             visit([&](std::size_t k, int nu, double weight, Cplx dV) {
                                 gradient += 2 * weight * std::real(std::conj(density[k](mu, nu)) * dV);
                             });
                             // Translating the projector reverses the AO-center derivative.
                             force[atom][axis] -= gradient;
                             force[A][axis] += gradient;
                         });
}

void gamma_projector_force_terms(const GpwGeometry& geometry,
                                 const std::vector<std::array<GridBasisFunction, 3>>& derivatives,
                                 std::span<const int> owner, double screen,
                                 const std::function<void(int, int, int, int, double)>& emit)
{
    projector_force_rows(geometry, derivatives, owner, screen, 1, 0,
                         [&](int atom, int A, int axis, int mu, auto visit) {
                             visit([&](std::size_t, int nu, double weight, Cplx dV) {
                                 const double coefficient = 2 * weight * dV.real();
                                 if (coefficient != 0)
                                 {
                                     emit(atom, axis, mu, nu, -coefficient);
                                     emit(A, axis, mu, nu, coefficient);
                                 }
                             });
                         });
}

template void add_nonlocal_kb_k_forces(const GpwGeometry& geometry,
                                       const std::vector<std::array<GridBasisFunction, 3>>& derivatives,
                                       std::span<const int> owner, std::span<const linalg::RealMatrix> density,
                                       double screen, std::vector<std::array<double, 3>>& force, double);
template void add_nonlocal_kb_k_forces(const GpwGeometry& geometry,
                                       const std::vector<std::array<GridBasisFunction, 3>>& derivatives,
                                       std::span<const int> owner, std::span<const CplxMatrix> density, double screen,
                                       std::vector<std::array<double, 3>>& force, double);

namespace
{
/// Position in the cell of an index beyond it, and the image it is in.
long wrap_index(long i, long n) { return ((i % n) + n) % n; }
long image_index(long i, long n) { return (i - wrap_index(i, n)) / n; }

/// Phases of the images a window covers: [k][axis][image - first image].
using WindowPhases = std::vector<std::array<std::vector<Cplx>, 3>>;

WindowPhases window_phases(const GaussianWindow& window, const UniformGrid& grid,
                           const std::vector<electronic::KPoint>& kpts)
{
    WindowPhases phases(kpts.size());
    for (std::size_t k = 0; k < kpts.size(); ++k)
    {
        for (int d = 0; d < 3; ++d)
        {
            const long first = image_index(window.lo[d], grid.n[d]);
            const long last = image_index(window.lo[d] + window.width[d] - 1, grid.n[d]);
            const double fraction = std::remainder(kpts[k].frac[d], 1.0);
            for (long t = first; t <= last; ++t)
            {
                // Preserve exact real phases at half-integral translations.
                // sin(pi*t) roundoff would create spurious imaginary support.
                if (std::abs(fraction) == 0.5)
                {
                    phases[k][d].emplace_back(t % 2 == 0 ? 1.0 : -1.0);
                    continue;
                }
                // The function in image t of the window is the one of the
                // atom moved by -t.
                const double arg = -kTwoPi * fraction * static_cast<double>(t);
                phases[k][d].emplace_back(std::cos(arg), std::sin(arg));
            }
        }
    }
    return phases;
}

/// Bloch sums along the z line through the window points (x, y) and their
/// images. The cutoff applies to one image of the whole function, neither to
/// a primitive nor to the sum of the images.
/// @param line Buffer for one image of the window.
/// @param sums One line of the cell for each k point.
void sum_line_images(const GridBasisFunction& bf, const GaussianWindow& window, const UniformGrid& grid, long x, long y,
                     const WindowPhases& phases, double eps, std::vector<double>& line, std::vector<Cplx>& sums)
{
    const auto& [lo, width, axis] = window;
    const long n2 = grid.n[2];
    const long first_image = image_index(lo[2], n2);
    const long last_image = image_index(lo[2] + width[2] - 1, n2);
    std::ranges::fill(sums, Cplx{});
    for (long i = x; i < lo[0] + width[0]; i += grid.n[0])
    {
        const long ti = image_index(i, grid.n[0]) - image_index(lo[0], grid.n[0]);
        for (long j = y; j < lo[1] + width[1]; j += grid.n[1])
        {
            const long tj = image_index(j, grid.n[1]) - image_index(lo[1], grid.n[1]);
            std::ranges::fill(line, 0.0);
            for (std::size_t a = 0; a < bf.size(); ++a)
            {
                const double xy =
                    bf[a].coeff * axis[0][a * width[0] + (i - lo[0])] * axis[1][a * width[1] + (j - lo[1])];
                const double* z = axis[2].data() + a * width[2];
                for (long t = 0; t < width[2]; ++t)
                    line[t] += xy * z[t];
            }
            for (long image = first_image; image <= last_image; ++image)
            {
                const long start = image * n2;
                const long end = std::min(n2, lo[2] + width[2] - start);
                for (long z = std::max(0L, lo[2] - start); z < end; ++z)
                {
                    const double value = line[start + z - lo[2]];
                    if (std::fabs(value) <= eps)
                        continue;
                    for (std::size_t k = 0; k < phases.size(); ++k)
                    {
                        const Cplx phase = phases[k][0][ti] * phases[k][1][tj] * phases[k][2][image - first_image];
                        sums[k * n2 + z] += phase * value;
                    }
                }
            }
        }
    }
}
// Pack the columns X = [Re chi; Im chi] on their separate exact supports.
// If a panel sees only home-cell values for an orbital, for example, it
// needs no imaginary row even at general k. Both contractions now cost
// O(points * (n_real + n_imag)^2) real operations without a phase cutoff.
struct PanelWork
{
    static constexpr int width = 64;
    BlochPanel scratch;
    std::vector<unsigned char> present;
    std::vector<double> y, matrix;

    void pack(BlochPanel& panel, const Cplx* values, int nb, long first, int count)
    {
        auto& [active, x, nr, offset, length] = panel;
        offset = first;
        length = count;
        present.assign(2 * static_cast<std::size_t>(nb), 0);
        for (int g = 0; g < count; ++g)
        {
            const auto* row = reinterpret_cast<const double*>(values + static_cast<std::size_t>(g) * nb);
            for (int i = 0; i < 2 * nb; ++i)
                present[i] |= static_cast<unsigned char>(row[i] != 0);
        }
        active.clear();
        for (int u = 0; u < nb; ++u)
        {
            if (present[2 * static_cast<std::size_t>(u)])
                active.push_back(u);
        }
        nr = static_cast<int>(active.size());
        for (int u = 0; u < nb; ++u)
        {
            if (present[2 * static_cast<std::size_t>(u) + 1])
                active.push_back(u);
        }
        const auto n = active.size();
        x.resize(n * count);
        for (int g = 0; g < count; ++g)
        {
            const Cplx* row = values + static_cast<std::size_t>(g) * nb;
            for (int i = 0; i < nr; ++i)
                x[g * n + i] = row[active[i]].real();
            for (std::size_t i = nr; i < n; ++i)
                x[g * n + i] = row[active[i]].imag();
        }
    }

    static long blocks(const KpointBasisGrid& grid, int ik)
    {
        return grid.panels.empty() ? (grid.npts + width - 1) / width : static_cast<long>(grid.panels[ik].size());
    }

    const BlochPanel& load(const KpointBasisGrid& grid, int ik, long t)
    {
        if (grid.panels.empty())
        {
            const long first = t * width;
            pack(scratch, grid.chi[ik].data() + first * grid.nb, grid.nb, first,
                 static_cast<int>(std::min<long>(width, grid.npts - first)));
        }
        const auto& panel = grid.panels.empty() ? scratch : grid.panels[ik][t];
        y.resize(panel.x.size());
        return panel;
    }
};

// An xy strip owns all its z lines. Fold images exactly as for the dense
// table, but keep only one strip per worker and pack neighbouring points
// together. This limits the union of AO supports and pays the O(Ngrid Nao)
// scan once per geometry, independent of spin and iteration count.
void pack_spatial_panels(KpointBasisGrid& kbg, const UniformGrid& grid, const std::vector<GridBasisFunction>& basis,
                         const std::vector<electronic::KPoint>& kpts, double eps)
{
    constexpr long side = 4;
    const long nx = grid.n[0];
    const long ny = grid.n[1];
    const long nz = grid.n[2];
    const long bx = (nx + side - 1) / side;
    const long by = (ny + side - 1) / side;
    const long bz = (nz + side - 1) / side;
    struct Orbital
    {
        int index;
        GaussianWindow window;
        WindowPhases phases;
    };
    std::vector<Orbital> orbitals;
    for (int u = 0; u < kbg.nb; ++u)
    {
        if (basis[u].empty())
            continue;
        GaussianWindow win(grid, basis[u], true, eps);
        auto phases = window_phases(win, grid, kpts);
        orbitals.push_back({u, std::move(win), std::move(phases)});
    }
    kbg.panels.resize(kpts.size());
    for (auto& blocks : kbg.panels)
        blocks.resize(bx * by * bz);
#pragma omp parallel
    {
        PanelWork work;
        std::vector<long> offsets(nz);
        std::vector<double> line;
        std::vector<Cplx> sums(kpts.size() * nz);
        std::vector<Cplx> strip;
#pragma omp for schedule(dynamic, 1)
        for (long tile = 0; tile < bx * by; ++tile)
        {
            const long x0 = tile / by * side;
            const long y0 = tile % by * side;
            const long dx = std::min(side, nx - x0);
            const long dy = std::min(side, ny - y0);
            // All complete x strips precede this strip, then y strips of width dx.
            const long base = (x0 * ny + dx * y0) * nz;
            const long area = dx * dy;
            const auto stride = static_cast<std::size_t>(area * nz) * kbg.nb;
            strip.assign(kpts.size() * stride, Cplx{});
            for (long row = 0; row < area; ++row)
            {
                const long i = x0 + row / dy;
                const long j = y0 + row % dy;
                for (long z = 0; z < nz; z += side)
                {
                    const long depth = std::min(side, nz - z);
                    const long first = base + z * area + row * depth;
                    for (long h = 0; h < depth; ++h)
                    {
                        offsets[z + h] = first + h - base;
                        kbg.gidx[first + h] = (i * ny + j) * nz + z + h;
                    }
                }
                for (const auto& [u, win, phases] : orbitals)
                {
                    const long x = wrap_index(i - win.lo[0], nx);
                    const long y = wrap_index(j - win.lo[1], ny);
                    if (x >= win.width[0] || y >= win.width[1])
                        continue;
                    line.resize(win.width[2]);
                    sum_line_images(basis[u], win, grid, win.lo[0] + x, win.lo[1] + y, phases, eps, line, sums);
                    for (std::size_t k = 0; k < kpts.size(); ++k)
                    {
                        for (long z = 0; z < nz; ++z)
                            strip[k * stride + offsets[z] * kbg.nb + u] = sums[k * nz + z];
                    }
                }
            }
            for (std::size_t k = 0; k < kpts.size(); ++k)
            {
                for (long z = 0; z < nz; z += side)
                {
                    auto& panel = kbg.panels[k][tile * bz + z / side];
                    work.pack(panel, strip.data() + k * stride + z * area * kbg.nb, kbg.nb, base + z * area,
                              static_cast<int>(area * std::min(side, nz - z)));
                }
            }
        }
    }
}
} // namespace

KpointBasisGrid build_kpoint_basis_grid(const UniformGrid& grid, const std::vector<GridBasisFunction>& basis,
                                        const std::vector<electronic::KPoint>& kpts, double eps, BlochLayout layout)
{
    KpointBasisGrid kbg;
    const int nb = static_cast<int>(basis.size());
    const int nk = static_cast<int>(kpts.size());
    const long npts = grid.npts();
    kbg.nb = nb;
    kbg.npts = npts;
    kbg.weight = grid.weight();
    if (layout == BlochLayout::panels)
    {
        kbg.gidx.resize(static_cast<std::size_t>(npts));
        pack_spatial_panels(kbg, grid, basis, kpts, eps);
        return kbg;
    }
    kbg.chi.assign(static_cast<std::size_t>(nk), std::vector<Cplx>(static_cast<std::size_t>(npts) * nb, Cplx(0, 0)));

#pragma omp parallel for schedule(dynamic, 1)
    for (int u = 0; u < nb; ++u)
    {
        const GridBasisFunction& bf = basis[static_cast<std::size_t>(u)];
        if (bf.empty())
            continue;
        const GaussianWindow window(grid, bf, /*periodic=*/true, eps);
        const auto phases = window_phases(window, grid, kpts);
        const long n0 = grid.n[0];
        const long n1 = grid.n[1];
        const long n2 = grid.n[2];
        std::vector<double> line(window.width[2]);
        std::vector<Cplx> sums(kpts.size() * n2);
        for (long x = window.lo[0]; x < window.lo[0] + std::min(window.width[0], n0); ++x)
        {
            const long i = wrap_index(x, n0);
            for (long y = window.lo[1]; y < window.lo[1] + std::min(window.width[1], n1); ++y)
            {
                const long j = wrap_index(y, n1);
                sum_line_images(bf, window, grid, x, y, phases, eps, line, sums);
                for (std::size_t k = 0; k < kpts.size(); ++k)
                {
                    for (long z = 0; z < n2; ++z)
                        kbg.chi[k][static_cast<std::size_t>((i * n1 + j) * n2 + z) * nb + u] = sums[k * n2 + z];
                }
            }
        }
    }
    return kbg;
}

std::vector<Cplx> KpointBasisGrid::unpack(std::size_t ik) const
{
    std::vector<Cplx> values(static_cast<std::size_t>(npts) * nb);
    const auto& blocks = panels.at(ik);
#pragma omp parallel for schedule(static)
    for (const auto& panel : blocks)
    {
        const auto n = panel.active.size();
        for (int g = 0; g < panel.count; ++g)
        {
            Cplx* row = values.data() + grid_index(panel.first + g) * nb;
            for (int i = 0; i < panel.nr; ++i)
                row[panel.active[i]].real(panel.x[g * n + i]);
            for (std::size_t i = panel.nr; i < n; ++i)
                row[panel.active[i]].imag(panel.x[g * n + i]);
        }
    }
    return values;
}

void collocate_density_k(const KpointBasisGrid& kbg, int ik, const CplxMatrix& P_k, double wk, std::vector<double>& rho)
{
    const long panels = PanelWork::blocks(kbg, ik);
#pragma omp parallel
    {
        PanelWork work;
#pragma omp for schedule(static)
        for (long t = 0; t < panels; ++t)
        {
            const auto& panel = work.load(kbg, ik, t);
            const int count = panel.count;
            const int n = static_cast<int>(panel.active.size());
            if (n == 0)
                continue;
            // For X = [Re chi; Im chi], Re(chi^T P conj(chi)) = X^T M X
            // with M = [[Re P, Im P], [-Im P, Re P]]. Hermitian P makes M
            // symmetric. Pack each diagonal block and double its cross terms
            // with earlier blocks. This halves the leading GEMM cost and
            // bounds the packed matrix by block * n doubles per worker.
            constexpr int block = 48;
            work.matrix.resize(panel.active.size() * std::min(n, block));
            for (int first = 0; first < n; first += block)
            {
                const int end = std::min(n, first + block);
                const int rows = end - first;
                const int split = std::clamp(panel.nr, first, end);
                for (int j = 0; j < end; ++j)
                {
                    const double scale = j < first ? 2.0 : 1.0;
                    const Cplx* row = &P_k(panel.active[j], 0);
                    double* dst = work.matrix.data() + static_cast<std::size_t>(j) * rows;
                    if (j < panel.nr)
                    {
                        for (int i = first; i < split; ++i)
                            dst[i - first] = scale * row[panel.active[i]].real();
                        for (int i = split; i < end; ++i)
                            dst[i - first] = scale * row[panel.active[i]].imag();
                    }
                    else
                    {
                        for (int i = first; i < split; ++i)
                            dst[i - first] = -scale * row[panel.active[i]].imag();
                        for (int i = split; i < end; ++i)
                            dst[i - first] = scale * row[panel.active[i]].real();
                    }
                }
                linalg::internal::gemm('N', 'N', rows, count, end, 1, work.matrix.data(), rows, panel.x.data(), n, 0,
                                       work.y.data() + first, n);
            }
            for (int g = 0; g < count; ++g)
            {
                double acc = 0;
                for (int i = 0; i < n; ++i)
                {
                    const auto p = static_cast<std::size_t>(g) * n + i;
                    acc += panel.x[p] * work.y[p];
                }
                rho[kbg.grid_index(panel.first + g)] += wk * acc;
            }
        }
    }
}

CplxMatrix integrate_potential_k(const KpointBasisGrid& kbg, int ik, const std::vector<double>& V_r)
{
    const int nb = kbg.nb;
    const long panels = PanelWork::blocks(kbg, ik);
    CplxMatrix V = xt::zeros<Cplx>({nb, nb});
    // Keep panel boundaries and the final fold independent of thread count.
    const std::size_t nn = static_cast<std::size_t>(nb) * nb;
    const device::ChunkedRange range(panels, device::block_reduce_chunks(nn * sizeof(Cplx)));
    const long nc = range.chunks();
    std::vector<Cplx> part(static_cast<std::size_t>(nc) * nn);
#pragma omp parallel for schedule(dynamic, 1)
    for (long c = 0; c < nc; ++c)
    {
        Cplx* Vloc = part.data() + static_cast<std::size_t>(c) * nn;
        PanelWork work;
        for (long t = range.begin(c); t < range.end(c); ++t)
        {
            const auto& panel = work.load(kbg, ik, t);
            const int count = panel.count;
            const int n = static_cast<int>(panel.active.size());
            if (n == 0)
                continue;
            // The diagonal blocks of X diag(w V) X^T contribute to Re V.
            // The off-diagonal blocks enter Im V with opposite signs from
            // conj(chi_u) chi_v. Scatter each block on its own AO support.
            for (int g = 0; g < count; ++g)
            {
                const double vg = kbg.weight * V_r[kbg.grid_index(panel.first + g)];
                for (int i = 0; i < n; ++i)
                {
                    const auto p = static_cast<std::size_t>(g) * n + i;
                    work.y[p] = vg * panel.x[p];
                }
            }
            // For X = [R; I] and signed D = diag(w V), X D X^T is symmetric.
            // Each GEMM covers a diagonal block and the rows below it, so
            // off-block pairs are computed only once. Both supports are sorted.
            constexpr int block = 48;
            work.matrix.resize(panel.active.size() * std::min(n, block));
            for (int first = 0; first < n; first += block)
            {
                const int rows = n - first;
                const int cols = std::min(rows, block);
                linalg::internal::gemm('N', 'T', rows, cols, count, 1, work.y.data() + first, n, panel.x.data() + first,
                                       n, 0, work.matrix.data(), rows);
                for (int j = first; j < first + cols; ++j)
                {
                    Cplx* row = Vloc + static_cast<std::size_t>(panel.active[j]) * nb;
                    const double* src = work.matrix.data() + static_cast<std::size_t>(j - first) * rows;
                    const int end = j < panel.nr ? panel.nr : n;
                    for (int i = j; i < end; ++i)
                        row[panel.active[i]] += src[i - first];
                    for (int i = end; i < n; ++i)
                        row[panel.active[i]] += Cplx(0, src[i - first]);
                }
            }
        }
    }
    for (long c = 0; c < nc; ++c)
    {
        const Cplx* block = part.data() + static_cast<std::size_t>(c) * nn;
        for (std::size_t i = 0; i < nn; ++i)
            V.data()[i] += block[i];
    }
    // The real upper triangle holds R D R^T + I D I^T. Antisymmetrize
    // R D I^T once after the fold to recover Im(conj(chi) D chi^T).
    for (int u = 0; u < nb; ++u)
    {
        V(u, u).imag(0);
        for (int v = u + 1; v < nb; ++v)
        {
            V(u, v).imag(V(u, v).imag() - V(v, u).imag());
            V(v, u) = std::conj(V(u, v));
        }
    }
    return V;
}

KOrth::KOrth(const CplxMatrix& S_k, double tau)
{
    const int n = static_cast<int>(S_k.shape(0));
    std::vector<double> s;
    CplxMatrix U;
    linalg::eigh_hermitian(S_k, s, U); // ascending
    s_min = s.empty() ? 0.0 : s[0];
    // A Bloch overlap is a Gram matrix at every k — a negative eigenvalue
    // means the phased lattice sum is WRONG, not ill-conditioned (same guard
    // as the Γ path).
    constexpr double kPsdTol = -1e-8;
    if (s_min < kPsdTol)
    {
        throw std::runtime_error("GPW kpoints: S_k is not positive semidefinite (s_min=" + std::to_string(s_min) +
                                 ") — the phased lattice sum is incomplete");
    }
    int first = 0;
    if (tau > 0)
    {
        while (first < n && s[static_cast<std::size_t>(first)] < tau)
            ++first;
    }
    n_dropped = first;
    const int m = n - first;
    if (m == 0)
    {
        throw std::runtime_error("GPW kpoints: every overlap eigenvalue below lindep threshold "
                                 "at this k — no basis left");
    }
    X = xt::zeros<Cplx>({n, m});
    for (int j = 0; j < m; ++j)
    {
        const double inv_sqrt = 1.0 / std::sqrt(s[first + j]);
        for (int i = 0; i < n; ++i)
            X(i, j) = U(i, first + j) * inv_sqrt;
    }
}

std::pair<std::vector<double>, CplxMatrix> diagonalize_k(const CplxMatrix& H_k, const KOrth& orth)
{
    // Dense complex products go through BLAS zgemm (linalg::c_mul /
    // linalg::c_dagger_mul, same row-major CplxMatrix type).
    const CplxMatrix Hp = linalg::c_dagger_mul(orth.X, linalg::c_mul(H_k, orth.X));
    std::vector<double> eps;
    CplxMatrix Cp;
    // Test the reduced operator, independent of the mesh or the rank of X.
    // An O(m²) scan avoids complex arithmetic in the O(m³) symmetric solve.
    // Even a tiny imaginary coupling can split a degenerate pair.
    if (std::ranges::all_of(Hp.storage(), [](Cplx z) { return z.imag() == 0.0; }))
    {
        const auto [levels, rotation] = xt::linalg::eigh(xt::real(Hp), 'L');
        eps.assign(levels.begin(), levels.end());
        Cp = rotation;
    }
    else
    {
        linalg::eigh_hermitian(Hp, eps, Cp);
    }
    return {std::move(eps), linalg::c_mul(orth.X, Cp)};
}

std::pair<std::vector<double>, CplxMatrix> natural_orbitals_k(const CplxMatrix& P_k, const CplxMatrix& S_k,
                                                              const KOrth& orth)
{
    return diagonalize_k(linalg::c_mul(S_k, linalg::c_mul(P_k, S_k)), orth);
}

CplxMatrix occupied_density_k(const CplxMatrix& C, std::span<const double> occ)
{
    const auto nb = C.shape(0);
    const auto nfill = std::min(C.shape(1), occ.size());
    // Methfessel-Paxton smearing has negative occupations, which count too.
    const auto counts = [](double f) { return std::abs(f) > 1e-14; };
    const auto active = static_cast<std::size_t>(std::ranges::count_if(occ.first(nfill), counts));
    if (active == 0)
        return xt::zeros<Cplx>({nb, nb});
    // Pack only contributing columns. The left factor carries the occupation
    // once, preserving the scalar contraction's screening and phase convention.
    CplxMatrix weighted = CplxMatrix::from_shape({nb, active});
    CplxMatrix adjoint = CplxMatrix::from_shape({active, nb});
    for (std::size_t i = 0; i < nb; ++i)
    {
        std::size_t b = 0;
        for (std::size_t o = 0; o < nfill; ++o)
        {
            if (!counts(occ[o]))
                continue;
            weighted(i, b) = occ[o] * C(i, o);
            adjoint(b++, i) = std::conj(C(i, o));
        }
    }
    return linalg::c_mul(weighted, adjoint);
}

CplxMatrix k_diis_error(const CplxMatrix& H, const CplxMatrix& P, const CplxMatrix& S, const CplxMatrix& X)
{
    const CplxMatrix comm = linalg::c_mul(H, linalg::c_mul(P, S)) - linalg::c_mul(S, linalg::c_mul(P, H));
    return linalg::c_dagger_mul(X, linalg::c_mul(comm, X));
}

namespace
{
/// Weights that minimize the residual with unit sum, by elimination with
/// partial pivoting.
/// @param gram Packed square of residual inner products, overwritten with the coefficients.
/// @param m Active history length.
/// @param M Scratch for the bordered system and its right-hand side.
/// @return Nothing for a zero history or a scaled pivot smaller than 1e-14.
std::span<const double> pulay_weights(std::span<double> gram, std::size_t m, std::span<double> M)
{
    // Scale only the Gram block by the largest squared residual norm.
    // In B c = lambda 1 with sum(c) = 1 this changes only lambda. A small
    // but independent history then survives the same relative pivot test.
    double scale = 0.0;
    for (std::size_t i = 0; i < m; ++i)
        scale = std::max(scale, gram[i * m + i]);
    if (!(scale > 0.0))
        return {};

    const std::size_t dim = m + 1;
    // Row major, with the right-hand side as the last column.
    std::fill_n(M.begin(), dim * (dim + 1), 0.0);
    const auto at = [&](std::size_t row, std::size_t column) -> double& { return M[row * (dim + 1) + column]; };
    for (std::size_t i = 0; i < m; ++i)
    {
        for (std::size_t j = 0; j < m; ++j)
            at(i, j) = gram[i * m + j] / scale;
        at(m, i) = at(i, m) = -1.0;
    }
    at(m, dim) = -1.0;
    for (std::size_t column = 0; column < dim; ++column)
    {
        std::size_t pivot = column;
        for (std::size_t row = column + 1; row < dim; ++row)
        {
            if (std::abs(at(row, column)) > std::abs(at(pivot, column)))
                pivot = row;
        }
        if (std::abs(at(pivot, column)) < 1e-14)
            return {};
        for (std::size_t j = 0; j <= dim && pivot != column; ++j)
            std::swap(at(column, j), at(pivot, j));
        for (std::size_t row = 0; row < dim; ++row)
        {
            const double factor = at(row, column) / at(column, column);
            if (row == column || factor == 0.0)
                continue;
            for (std::size_t j = column; j <= dim; ++j)
                at(row, j) -= factor * at(column, j);
        }
    }
    for (std::size_t i = 0; i < m; ++i)
        gram[i] = at(i, dim) / at(i, i);
    return gram.first(m);
}
} // namespace

KDiis::KDiis(int max_vectors, std::vector<double> weights, const SpinMatrices& H, const SpinMatrices& e, Reducer sum)
    : weights_(std::move(weights)), sum_(std::move(sum))
{
    if (max_vectors < 1)
        throw std::invalid_argument("KDiis: history depth must be positive");
    const auto depth = static_cast<std::size_t>(max_vectors);
    h_hist_.assign(depth, H);
    e_hist_.assign(depth, e);
    local_gram_.resize({depth, depth});
    packed_.resize(depth * depth);
    augmented_.resize((depth + 1) * (depth + 2));
}

void KDiis::step(SpinMatrices& H, const SpinMatrices& e)
{
    const auto depth = h_hist_.size();
    const auto slot = [&](std::size_t i) { return (first_ + i) % depth; };
    if (count_ == depth)
    {
        first_ = slot(1);
    }
    else
    {
        ++count_;
    }
    const auto m = count_;
    const auto newest = slot(m - 1);
    for (std::size_t spin = 0; spin < H.size(); ++spin)
    {
        for (std::size_t k = 0; k < weights_.size(); ++k)
        {
            std::copy_n(H[spin][k].data(), H[spin][k].size(), h_hist_[newest][spin][k].data());
            std::copy_n(e[spin][k].data(), e[spin][k].size(), e_hist_[newest][spin][k].data());
        }
    }

    // Only one physical slot changed. Keep its products local and pack the
    // active block in chronological order for the reducer and pivot search.
#pragma omp parallel for schedule(static)
    for (std::size_t j = 0; j < m; ++j)
    {
        double val = 0.0;
        for (std::size_t spin = 0; spin < e.size(); ++spin)
        {
            for (std::size_t ik = 0; ik < weights_.size(); ++ik)
            {
                const CplxMatrix& ei = e_hist_[newest][spin][ik];
                const CplxMatrix& ej = e_hist_[j][spin][ik];
                // Non-owned k points are empty and contribute on the owning rank.
                if (ei.size() == 0 || ej.size() == 0)
                    continue;
                double product = 0.0;
                for (std::size_t t = 0; t < ei.size(); ++t)
                    product += (std::conj(ei.data()[t]) * ej.data()[t]).real();
                val += std::abs(weights_[ik]) * product;
            }
        }
        local_gram_(newest, j) = local_gram_(j, newest) = val;
    }
    if (m < 2)
        return;
    for (std::size_t i = 0; i < m; ++i)
    {
        for (std::size_t j = 0; j < m; ++j)
            packed_[i * m + j] = local_gram_(slot(i), slot(j));
    }
    if (sum_)
        sum_(packed_.data(), static_cast<int>(m * m));
    const auto c = pulay_weights(packed_, m, augmented_);
    if (c.empty())
        return;

    for (std::size_t spin = 0; spin < H.size(); ++spin)
    {
        for (std::size_t k = 0; k < weights_.size(); ++k)
        {
            auto& mixed = H[spin][k];
            mixed.fill(Cplx{});
            for (std::size_t i = 0; i < m; ++i)
            {
                const auto& saved = h_hist_[slot(i)][spin][k];
                for (std::size_t t = 0; t < mixed.size(); ++t)
                    mixed.data()[t] += c[i] * saved.data()[t];
            }
        }
    }
}

} // namespace ATV::cpu::gpw::internal
