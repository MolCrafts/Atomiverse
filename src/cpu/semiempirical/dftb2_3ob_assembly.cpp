/// @file src/cpu/semiempirical/dftb2_3ob_assembly.cpp
/// @brief Hamiltonian, overlap and repulsive energy for molecular and periodic 3ob DFTB2.
#include "dftb2_workspace.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma.h"

namespace ATV::cpu::semiempirical
{
using internal::fill_sk_block_3ob;
using internal::pair_3ob;
using internal::rep_3ob;

double DFTB2::Workspace::assemble_periodic_3ob(const internal::DftbImages& images)
{
    const auto& el = elements_3ob;
    const auto& ao0 = offsets_3ob;
    const auto& Z = spin_species;
    double e_repulsive = 0.;
    if (mesh_3ob)
        mesh_3ob->reset(H0);
    for (int a = 0; a < gamma_atoms; ++a)
    {
        const auto& ea = *el[a];
        const int ia = ao0[a];
        auto bond = [&](int b, double dx, double dy, double dz, double r, internal::Dftb3KMesh::Image image = {}) {
            if (!(r > 1e-12))
                throw std::invalid_argument("DFTB2: coincident periodic atoms");
            const auto& eb = *el[b];
            e_repulsive += (mesh_3ob && a != b ? 1. : .5) * rep_3ob(pair_3ob(Z[a], Z[b]), r);
            if (r > internal::sk_cutoff_3ob(Z[a], Z[b]))
                return;
            // The SK writer sets both transposes. Separate the scratch
            // blocks even for a self-image, and sum only this direction.
            fill_sk_block_3ob(ea, eb, Z[a], Z[b], dx, dy, dz, r, block_h, block_s, 0, 4);
            if (mesh_3ob)
            {
                mesh_3ob->add_block(image, ia, ao0[b], ea.n_ao, eb.n_ao, block_h, block_s);
                return;
            }
            for (int j = 0; j < eb.n_ao; ++j)
            {
                for (int i = 0; i < ea.n_ao; ++i)
                {
                    H0(ia + i, ao0[b] + j) += block_h(i, 4 + j);
                    S(ia + i, ao0[b] + j) += block_s(i, 4 + j);
                }
            }
        };
        if (mesh_3ob)
        {
            images.translated_bonds(a, bond);
        }
        else
        {
            images.bonds(a, bond);
        }
    }
    return e_repulsive;
}

double DFTB2::Workspace::assemble_3ob(const internal::DftbImages* images, const PairList* molecule)
{
    const auto& el = elements_3ob;
    const auto& ao0 = offsets_3ob;
    const auto& Z = spin_species;
    const int n_at = gamma_atoms;
    const auto& [x_b, y_b, z_b] = coordinates_3ob;
    auto dist = [&](int i, int j, double& dx, double& dy, double& dz) {
        dx = x_b[static_cast<std::size_t>(j)] - x_b[static_cast<std::size_t>(i)];
        dy = y_b[static_cast<std::size_t>(j)] - y_b[static_cast<std::size_t>(i)];
        dz = z_b[static_cast<std::size_t>(j)] - z_b[static_cast<std::size_t>(i)];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    double e_repulsive = 0.;
    H0.fill(0.0);
    S.fill(0.0);

    for (int a = 0; a < n_at; ++a)
    {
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
    }
    if (images)
    {
        const double e_periodic = assemble_periodic_3ob(*images) * units::kHartreeInEv;
        if (!mesh_3ob)
            H0 *= units::kHartreeInEv;
        return e_periodic;
    }

    const auto* tables = owner->imported_set();

    for (int a = 0; a < n_at; ++a)
    {
        const auto& ea = *el[a];
        const int ia = ao0[a];
        auto direct = [&](int b) {
            const auto& eb = *el[static_cast<std::size_t>(b)];
            double dx = 0;
            double dy = 0;
            double dz = 0;
            const double r = dist(a, b, dx, dy, dz);
            if (molecule && !(r > 1e-12))
                throw std::invalid_argument("DFTB2: coincident molecular atoms");
            e_repulsive += rep_3ob(pair_3ob(Z[a], Z[b], tables), r);
            if (r > internal::sk_cutoff_3ob(Z[a], Z[b], tables))
                return;
            fill_sk_block_3ob(ea, eb, Z[static_cast<std::size_t>(a)], Z[static_cast<std::size_t>(b)], dx, dy, dz, r, H0,
                              S, ia, ao0[static_cast<std::size_t>(b)], tables);
        };
        if (molecule)
        {
            internal::molecular_bonds_3ob(*molecule, a, direct);
        }
        else
        {
            for (int b = a + 1; b < n_at; ++b)
                direct(b);
        }
    }

    H0 *= units::kHartreeInEv;
    return e_repulsive * units::kHartreeInEv;
}

} // namespace ATV::cpu::semiempirical
