/// @file src/cpu/semiempirical/dftb2_forces.cpp
/// @brief Molecular and Gamma-point forces and cell stress for DFTB2 on the mio set.
#include "dftb2_forces.h"
#include "dftb2_forces_common.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/cpu/semiempirical/internal/mio_sk_block.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

namespace
{

/// Σ_ij P^σ (∂H⁰ + ε^σ ∂S) − W^σ ∂S over one AO block and both spins.
/// Resolved spins add ±½(W m) of the two shells to the atomic shifts.
template <class Density>
double contract_block(const linalg::RealMatrix& dH0, const linalg::RealMatrix& dS, const Density& Pa, const Density& Pb,
                      const linalg::RealMatrix& Wa, const linalg::RealMatrix& Wb, int ia, int na, int ib, int nb,
                      double shift_a, double shift_b, const internal::ShellSpin* shells, double p_a = 0.,
                      double p_b = 0.)
{
    double acc = 0;
    for (int i = 0; i < na; ++i)
    {
        for (int j = 0; j < nb; ++j)
        {
            const double ds = dS(i, j);
            const double dh = dH0(i, j) + ((i ? p_a : 0.) + (j ? p_b : 0.)) * ds;
            double spin = 0.0;
            if (shells)
            {
                const int l = shells->ao_shell[ia + i];
                const int m = shells->ao_shell[ib + j];
                spin = 0.5 * (shells->shift[l] + shells->shift[m]);
            }
            acc += Pa(ia + i, ib + j) * (dh + (shift_a + spin) * ds) - Wa(ia + i, ib + j) * ds;
            acc += Pb(ia + i, ib + j) * (dh + (shift_b - spin) * ds) - Wb(ia + i, ib + j) * ds;
        }
    }
    return acc;
}

} // namespace

template <class Density>
void analytic_forces_stress(int n_at, const std::vector<const DftbElementRow*>& el, const std::vector<int>& ao0,
                            const int* type, const StorageReal* x, const StorageReal* y, const StorageReal* z,
                            const cpu::Box& box, const internal::GammaLattice& gam, const std::vector<double>& dq,
                            const std::vector<double>& mspin, const std::vector<double>& spin_w_ev,
                            const linalg::RealMatrix& Wa, const linalg::RealMatrix& Wb, AccReal* fx, AccReal* fy,
                            AccReal* fz, bool want_forces, double* stress_voigt /* nullable, length 6 */,
                            const Density& Pa, const Density& Pb, const internal::ShellSpin* shells,
                            const std::array<double, 3>& field, const double* atomic_shift)
{
    // In resolved mode contract_block adds ±(W m) at the two AO endpoints.
    // Use the s shift as the common part. Each p endpoint contributes
    // half the difference to the overlap derivative, for both spins.
    std::vector<double> p_shift(n_at, 0.);
    std::vector<double> eps_at_a(static_cast<std::size_t>(n_at), 0.0);
    std::vector<double> eps_at_b(static_cast<std::size_t>(n_at), 0.0);
    for (int a = 0; a < n_at; ++a)
    {
        const int site = gam.first_site(a);
        const double s_shift = gam.potential(dq, site);
        if (gam.first_site(a + 1) > site + 1)
            p_shift[a] = 0.5 * (gam.potential(dq, site + 1) - s_shift);
        const double shift = s_shift + field_shift(field, x[a], y[a], z[a]) + (atomic_shift ? atomic_shift[a] : 0.);
        const double vs = shells ? 0.0 : spin_w_ev[static_cast<std::size_t>(a)] * mspin[static_cast<std::size_t>(a)];
        eps_at_a[static_cast<std::size_t>(a)] = shift + vs;
        eps_at_b[static_cast<std::size_t>(a)] = shift - vs;
    }

    // One SK block spans at most 9×9 AOs (s + p + d). Sizing this scratch by the
    // whole basis and re-zeroing it per pair-image made the force walk
    // O(N²·n_ao²): 141 MB of memset for every bond in a 1088-atom cell.
    // `set_block_derivative` assigns every element it reads back, so the
    // scratch needs neither the size nor the zeroing.
    constexpr int kSkBlock = 9;
    linalg::RealMatrix dH0[3] = {xt::zeros<double>({kSkBlock, kSkBlock}), xt::zeros<double>({kSkBlock, kSkBlock}),
                                 xt::zeros<double>({kSkBlock, kSkBlock})};
    linalg::RealMatrix dS[3] = {xt::zeros<double>({kSkBlock, kSkBlock}), xt::zeros<double>({kSkBlock, kSkBlock}),
                                xt::zeros<double>({kSkBlock, kSkBlock})};

    // Accumulate ∂E/∂ε (before −1/Ω) in Voigt order.
    double dE_de[6] = {0, 0, 0, 0, 0, 0};

    const auto images = lattice_images_for(box, el, gam.periodic());

    for (int a = 0; a < n_at; ++a)
    {
        const auto& ea = *el[static_cast<std::size_t>(a)];
        const int ia = ao0[static_cast<std::size_t>(a)];
        const auto xa = static_cast<double>(x[a]);
        const auto ya = static_cast<double>(y[a]);
        const auto za = static_cast<double>(z[a]);
        for (int b : gam.upper_neighbors(a))
        {
            const auto& eb = *el[static_cast<std::size_t>(b)];
            const int ib = ao0[static_cast<std::size_t>(b)];
            const auto xb = static_cast<double>(x[b]);
            const auto yb = static_cast<double>(y[b]);
            const auto zb = static_cast<double>(z[b]);
            const double rcut = pair_rcut_A(ea, eb, type[a], type[b]);
            const double shift_a =
                0.5 * (eps_at_a[static_cast<std::size_t>(a)] + eps_at_a[static_cast<std::size_t>(b)]);
            const double shift_b =
                0.5 * (eps_at_b[static_cast<std::size_t>(a)] + eps_at_b[static_cast<std::size_t>(b)]);
            const int na = ea.n_ao;
            const int nb = eb.n_ao;

            for (const auto& T : images)
            {
                const double dx = xb + T.tx - xa;
                const double dy = yb + T.ty - ya;
                const double dz = zb + T.tz - za;
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (r < 1e-12)
                    continue;
                const double dir[3] = {dx / r, dy / r, dz / r};
                // ∂E/∂bond for this image = the force on atom a (F_b = −F_a).
                double F_a[3] = {0, 0, 0};

                if (r <= rcut)
                {
                    internal::MioSketchPair{ea, eb}.set_block_derivative(dx, dy, dz, r, dH0, dS, 0, 0);
                    for (int k = 0; k < 3; ++k)
                    {
                        const double acc = contract_block(dH0[k], dS[k], Pa, Pb, Wa, Wb, ia, na, ib, nb, shift_a,
                                                          shift_b, shells, p_shift[a], p_shift[b]);
                        // Factor 2: only the A–B upper block is contracted.
                        F_a[k] += 2.0 * acc;
                    }

                    // The γ share of the gradient is NOT here: γ is Ewald
                    // summed, so its derivative has a reciprocal half that no
                    // real-space SK walk can see. `GammaLattice::add_gradient`
                    // owns the whole of it, below.
                    const double dErep_dr = pair_repulsive_dE_dr(type[a], type[b], r);
                    for (int k = 0; k < 3; ++k)
                        F_a[k] += dErep_dr * dir[k];
                }

                if (want_forces && fx && fy && fz)
                {
                    add_pair_force(F_a, a, b, fx, fy, fz);
                }

                if (stress_voigt)
                {
                    add_bond_strain(F_a, {dx, dy, dz}, dE_de);
                }
            }
        }
    }

    if (stress_voigt)
    {
        add_self_image_strain(
            el, ao0, type, images, eps_at_a, eps_at_b, dE_de,
            [&](const LatVec& T, double r, const DftbElementRow& e, int ia, double shift_a, double shift_b,
                double (&dE_dT)[3]) {
                internal::MioSketchPair{e, e}.set_block_derivative(T.tx, T.ty, T.tz, r, dH0, dS, 0, 0);
                for (int k = 0; k < 3; ++k)
                {
                    dE_dT[k] =
                        contract_block(dH0[k], dS[k], Pa, Pb, Wa, Wb, ia, e.n_ao, ia, e.n_ao, shift_a, shift_b, shells);
                }
            });
    }

    add_gamma_gradient(gam, dq, want_forces, fx, fy, fz, stress_voigt ? dE_de : nullptr);

    if (stress_voigt)
    {
        const double vol = box.volume();
        if (vol <= 0.0)
            throw std::runtime_error("DFTB2: non-positive box volume for stress");
        for (int v = 0; v < 6; ++v)
            stress_voigt[v] = -dE_de[v] / vol;
    }
}

// The densities that DFTB2 passes: a spin density, or half of the closed-shell one.
using HalfDensity = decltype(0.5 * std::declval<linalg::RealMatrix&>());
template void analytic_forces_stress(int n_at, const std::vector<const DftbElementRow*>& el,
                                     const std::vector<int>& ao0, const int* type, const StorageReal* x,
                                     const StorageReal* y, const StorageReal* z, const cpu::Box& box,
                                     const internal::GammaLattice& gam, const std::vector<double>& dq,
                                     const std::vector<double>& mspin, const std::vector<double>& spin_w_ev,
                                     const linalg::RealMatrix& Wa, const linalg::RealMatrix& Wb, AccReal* fx,
                                     AccReal* fy, AccReal* fz, bool want_forces, double* stress_voigt,
                                     const linalg::RealMatrix& Pa, const linalg::RealMatrix& Pb,
                                     const internal::ShellSpin* shells, const std::array<double, 3>& field,
                                     const double* atomic_shift);
template void analytic_forces_stress(int n_at, const std::vector<const DftbElementRow*>& el,
                                     const std::vector<int>& ao0, const int* type, const StorageReal* x,
                                     const StorageReal* y, const StorageReal* z, const cpu::Box& box,
                                     const internal::GammaLattice& gam, const std::vector<double>& dq,
                                     const std::vector<double>& mspin, const std::vector<double>& spin_w_ev,
                                     const linalg::RealMatrix& Wa, const linalg::RealMatrix& Wb, AccReal* fx,
                                     AccReal* fy, AccReal* fz, bool want_forces, double* stress_voigt,
                                     const HalfDensity& Pa, const HalfDensity& Pb, const internal::ShellSpin* shells,
                                     const std::array<double, 3>& field, const double* atomic_shift);

} // namespace ATV::cpu::semiempirical::internal::dftb2
