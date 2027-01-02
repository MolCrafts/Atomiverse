/// @file src/cpu/semiempirical/dftb2_hamiltonian.cpp
/// @brief Pair tables, lattice images, H0, overlap and repulsion of DFTB2 on the mio set.
#include "dftb2_hamiltonian.h"
#include "dftb2_pairs.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/semiempirical/internal/mio_sk_block.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

namespace
{

/// @brief Enumerate lattice translations with |T| ≲ max_cut + cell edge.
/// Columns of `cell` are lattice vectors (matches Box). Includes T = 0.
std::vector<LatVec> enumerate_lattice(const Mat3& cell, double max_cut)
{
    const cpu::Box geometry(cell);
    int nmax[3];
    for (int d = 0; d < 3; ++d)
        nmax[d] = std::max(1, static_cast<int>(std::ceil(max_cut / geometry.face_height(d))) + 1);

    std::vector<LatVec> out;
    out.reserve((2 * static_cast<std::size_t>(nmax[0]) + 1) * (2 * nmax[1] + 1) * (2 * nmax[2] + 1));
    for (int n0 = -nmax[0]; n0 <= nmax[0]; ++n0)
    {
        for (int n1 = -nmax[1]; n1 <= nmax[1]; ++n1)
        {
            for (int n2 = -nmax[2]; n2 <= nmax[2]; ++n2)
            {
                const double tx = n0 * static_cast<double>(cell(0, 0)) + n1 * static_cast<double>(cell(0, 1)) +
                                  n2 * static_cast<double>(cell(0, 2));
                const double ty = n0 * static_cast<double>(cell(1, 0)) + n1 * static_cast<double>(cell(1, 1)) +
                                  n2 * static_cast<double>(cell(1, 2));
                const double tz = n0 * static_cast<double>(cell(2, 0)) + n1 * static_cast<double>(cell(2, 1)) +
                                  n2 * static_cast<double>(cell(2, 2));
                out.push_back({tx, ty, tz, n0, n1, n2});
            }
        }
    }
    return out;
}

/// Longest range at which any mio SK / short-range γ term is still nonzero [Å].
double max_sk_cutoff(const std::vector<const DftbElementRow*>& el)
{
    double max_cut = 0;
    for (const auto* e : el)
        max_cut = std::max(max_cut, e->r_cut);
    // mio-1-1 pair cutoffs (SK grid + distFudge) may outrange element r_cut.
    for (const auto& p : basis_data::kMioSkPairs)
    {
        max_cut = std::max(max_cut, internal::MioSkTable{p.za, p.zb}.cutoff());
    }
    return (max_cut < 1e-12) ? 1.0 : max_cut;
}

} // namespace

const DftbElementRow& element_row(int z)
{
    for (const auto& row : basis_data::kMioSpdElements)
    {
        if (row.z == z)
            return row;
    }
    for (const auto& row : basis_data::kDftbElements)
    {
        if (row.z == z)
            return row;
    }
    throw std::runtime_error("DFTB2: unsupported element Z=" + std::to_string(z) + " (mio tables cover H/C/N/O/P/S)");
}

std::vector<LatVec> lattice_images_for(const cpu::Box& box, const std::vector<const DftbElementRow*>& el, bool periodic)
{
    if (!periodic)
        return {LatVec{}};
    return enumerate_lattice(box.cell(), max_sk_cutoff(el));
}

internal::GammaLattice build_gamma(const std::vector<const DftbElementRow*>& el, const StorageReal* x,
                                   const StorageReal* y, const StorageReal* z, const cpu::Box& box, bool periodic,
                                   double ewald_cutoff, double ewald_accuracy, const DftbImages* images)
{
    const std::size_t n = el.size();
    std::vector<double> u(n);
    std::vector<double> xa(n);
    std::vector<double> ya(n);
    std::vector<double> za(n);
    for (std::size_t a = 0; a < n; ++a)
    {
        u[a] = el[a]->hubbard_u;
        xa[a] = static_cast<double>(x[a]);
        ya[a] = static_cast<double>(y[a]);
        za[a] = static_cast<double>(z[a]);
    }
    if (images)
    {
        internal::GammaLattice gamma(static_cast<int>(n), ewald_cutoff, ewald_accuracy);
        gamma.prepare_screened(u.data(), box);
        gamma.refresh_points(xa.data(), ya.data(), za.data(), box, images);
        return gamma;
    }
    return internal::GammaLattice{static_cast<int>(n), u.data(),      xa.data(), ya.data(), za.data(), box, periodic,
                                  ewald_cutoff,        ewald_accuracy};
}

void build_h0_s(const MioSystem& system, bool periodic, linalg::RealMatrix& H0, linalg::RealMatrix& S,
                const std::vector<std::vector<int>>& rows)
{
    const int n_at = system.atoms();
    const int n_ao = system.orbitals();
    const auto& el = system.elements;
    const auto& ao0 = system.first;
    const auto* x = system.x;
    const auto* y = system.y;
    const auto* z = system.z;
    H0.resize({static_cast<std::size_t>(n_ao), static_cast<std::size_t>(n_ao)});
    S.resize(H0.shape());
    H0.fill(0.0);
    S.fill(0.0);

    // Onsite (T = 0, a = b): diagonal e_s / e_p / e_d and S = 1.
    for (int a = 0; a < n_at; ++a)
    {
        const auto& ea = *el[static_cast<std::size_t>(a)];
        const int ia = ao0[static_cast<std::size_t>(a)];
        H0(ia, ia) = ea.e_s;
        S(ia, ia) = 1.0;
        for (int i = 1; i < ea.n_ao; ++i)
        {
            H0(ia + i, ia + i) = i < 4 ? ea.e_p : ea.e_d;
            S(ia + i, ia + i) = 1.;
        }
    }

    if (system.images)
    {
        for (int a = 0; a < n_at; ++a)
        {
            system.image_bonds(a, [&](int b, double dx, double dy, double dz, double r, const auto& ab) {
                MioSketchPair{*el[a], *el[b]}.add_block(dx, dy, dz, r, H0, S, ao0[a], ao0[b], ab, system.table(b, a));
            });
        }
        return;
    }
    const auto images = lattice_images_for(*system.box, el, periodic);
    // Lattice sum over ordered pairs (a,b) and images T of B.
    //
    // Threaded over A: `add_block` writes rows ia..ia+na of H0/S, and those
    // rows belong to A alone, so ordered pairs need no synchronisation.
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8)
#endif
    for (int a = 0; a < n_at; ++a)
    { // NOLINT(openmp-exception-escape): element_row accepted every species, so each SK table exists
        const auto& ea = *el[static_cast<std::size_t>(a)];
        const int ia = ao0[static_cast<std::size_t>(a)];
        const auto xa = static_cast<double>(x[a]);
        const auto ya = static_cast<double>(y[a]);
        const auto za = static_cast<double>(z[a]);
        const int count = rows.empty() ? n_at : static_cast<int>(rows[a].size());
        for (int k = 0; k < count; ++k)
        {
            const int b = rows.empty() ? k : rows[a][k];
            const auto& eb = *el[static_cast<std::size_t>(b)];
            const int ib = ao0[static_cast<std::size_t>(b)];
            const auto xb = static_cast<double>(x[b]);
            const auto yb = static_cast<double>(y[b]);
            const auto zb = static_cast<double>(z[b]);
            const auto ab = system.table(a, b);
            const auto ba = system.table(b, a);
            const double rcut = ab.cutoff();
            for (const auto& T : images)
            {
                const double dx = xb + T.tx - xa;
                const double dy = yb + T.ty - ya;
                const double dz = zb + T.tz - za;
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (r < 1e-12 || r > rcut)
                    continue;
                internal::MioSketchPair{ea, eb}.add_block(dx, dy, dz, r, H0, S, ia, ib, ab, ba);
            }
        }
    }
}

double repulsive_energy(const MioSystem& system, bool periodic, const std::vector<std::vector<int>>& rows)
{
    const int n_at = system.atoms();
    const auto* x = system.x;
    const auto* y = system.y;
    const auto* z = system.z;
    double e_rep = 0;
    if (system.images)
    {
        for (int a = 0; a < n_at; ++a)
        {
            system.image_bonds(
                a, [&](int, double, double, double, double r, const auto& ab) { e_rep += 0.5 * ab.repulsive(r); });
        }
        return e_rep;
    }
    const auto images = lattice_images_for(*system.box, system.elements, periodic);
    for (int a = 0; a < n_at; ++a)
    {
        const auto xa = static_cast<double>(x[a]);
        const auto ya = static_cast<double>(y[a]);
        const auto za = static_cast<double>(z[a]);
        const int count = rows.empty() ? n_at : static_cast<int>(rows[a].size());
        for (int k = 0; k < count; ++k)
        {
            const int b = rows.empty() ? k : rows[a][k];
            const auto xb = static_cast<double>(x[b]);
            const auto yb = static_cast<double>(y[b]);
            const auto zb = static_cast<double>(z[b]);
            const auto table = system.table(a, b);
            const double rcut = table.cutoff();
            for (const auto& T : images)
            {
                const double dx = xb + T.tx - xa;
                const double dy = yb + T.ty - ya;
                const double dz = zb + T.tz - za;
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (r < 1e-12 || r > rcut)
                    continue;
                // 1/2 for double-counting over ordered (a,b,T).
                e_rep += 0.5 * table.repulsive(r);
            }
        }
    }
    return e_rep;
}

void apply_shift(const linalg::RealMatrix& H0, const linalg::RealMatrix& S, std::span<const double> potential,
                 linalg::RealMatrix& H)
{
    for (std::size_t j = 0; j < potential.size(); ++j)
    {
        for (std::size_t i = 0; i < potential.size(); ++i)
            H(i, j) = H0(i, j) + 0.5 * (potential[i] + potential[j]) * S(i, j);
    }
}

} // namespace ATV::cpu::semiempirical::internal::dftb2
