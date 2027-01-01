/// @file src/cpu/semiempirical/dftb2_forces.cpp
/// @brief Analytic nuclear gradient and cell stress of DFTB2 on the mio set.
#include "dftb2_forces.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/cpu/semiempirical/internal/mio_sk_block.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

namespace
{

double pair_repulsive_dE_dr(int za, int zb, double r_A) { return internal::MioSkTable{za, zb}.d_repulsive_dr(r_A); }

/// The force on a from the bond a→b is ∂E/∂R; b feels the opposite.
void add_pair_force(const double (&dE_dR)[3], int a, int b, AccReal* fx, AccReal* fy, AccReal* fz)
{
    fx[a] += static_cast<AccReal>(dE_dR[0]);
    fy[a] += static_cast<AccReal>(dE_dR[1]);
    fz[a] += static_cast<AccReal>(dE_dR[2]);
    fx[b] -= static_cast<AccReal>(dE_dR[0]);
    fy[b] -= static_cast<AccReal>(dE_dR[1]);
    fz[b] -= static_cast<AccReal>(dE_dR[2]);
}

/// Add the bond R [Å] to ∂E/∂ε in the order xx, yy, zz, xy, xz, yz.
void add_bond_strain(const double (&dE_dR)[3], const double (&R)[3], double (&dE_de)[6])
{
    dE_de[0] += dE_dR[0] * R[0];
    dE_de[1] += dE_dR[1] * R[1];
    dE_de[2] += dE_dR[2] * R[2];
    dE_de[3] += dE_dR[0] * R[1] + dE_dR[1] * R[0];
    dE_de[4] += dE_dR[0] * R[2] + dE_dR[2] * R[0];
    dE_de[5] += dE_dR[1] * R[2] + dE_dR[2] * R[1];
}

/// Fold γ's own gradient into the accumulators the SK walk already fills.
///
/// γ is Ewald-summed, so its derivative has a reciprocal half that no
/// real-space walk can produce; `GammaLattice` owns value and derivative
/// together so the two cannot drift apart.
void add_gamma_gradient(const internal::GammaLattice& gam, const std::vector<double>& dq, bool want_forces, AccReal* fx,
                        AccReal* fy, AccReal* fz, double* dE_de)
{
    const std::size_t n = gam.molecular_rows().empty() ? dq.size() : gam.molecular_rows().size();
    const bool f = want_forces && fx != nullptr && fy != nullptr && fz != nullptr;
    if (!f && dE_de == nullptr)
        return;
    std::vector<double> gx;
    std::vector<double> gy;
    std::vector<double> gz;
    if (f)
    {
        gx.assign(n, 0.0);
        gy.assign(n, 0.0);
        gz.assign(n, 0.0);
    }
    gam.add_gradient(dq.data(), f ? gx.data() : nullptr, f ? gy.data() : nullptr, f ? gz.data() : nullptr, dE_de);
    if (f)
    {
        for (std::size_t a = 0; a < n; ++a)
        {
            fx[a] += static_cast<AccReal>(gx[a]);
            fy[a] += static_cast<AccReal>(gy[a]);
            fz[a] += static_cast<AccReal>(gz[a]);
        }
    }
}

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

/// Strain derivative of the self-images (A, A+T). The bond is T alone,
/// independent of every nuclear coordinate, so they carry **no force** — but
/// |T| scales with the cell, so the virial must carry them. Omitting them is
/// invisible for a molecule in a large box (every image is beyond r_cut) and
/// wrong for any cell whose own images sit inside it.
///
/// @param contract Writes ∂E/∂T of the SK block of one image. The derivative
///                 of γ is not part of it; `GammaLattice::add_gradient` owns it.
template <class Contract>
void add_self_image_strain(const std::vector<const DftbElementRow*>& el, const std::vector<int>& ao0, const int* type,
                           const std::vector<LatVec>& images, const std::vector<double>& eps_at_a,
                           const std::vector<double>& eps_at_b, double (&dE_de)[6], Contract contract)
{
    for (std::size_t a = 0; a < el.size(); ++a)
    {
        const auto& ea = *el[a];
        const double rcut = pair_rcut_A(ea, ea, type[a], type[a]);
        for (const auto& T : images)
        {
            const double r = std::sqrt(T.tx * T.tx + T.ty * T.ty + T.tz * T.tz);
            if (r < 1e-12 || r > rcut)
                continue;
            const double dir[3] = {T.tx / r, T.ty / r, T.tz / r};
            // Factor 1: the image walk already visits both T and −T, and the
            // (a,a) block is contracted whole, not upper-triangle only.
            // ½(ε_A + ε_A) = ε_A is the Mulliken split of the a<b blocks.
            double dE_dT[3] = {0, 0, 0};
            contract(T, r, ea, ao0[a], eps_at_a[a], eps_at_b[a], dE_dT);
            // E_rep is half-weighted per ordered image.
            const double half_pair = 0.5 * pair_repulsive_dE_dr(type[a], type[a], r);
            for (int k = 0; k < 3; ++k)
                dE_dT[k] += half_pair * dir[k];
            add_bond_strain(dE_dT, {T.tx, T.ty, T.tz}, dE_de);
        }
    }
}

} // namespace

double add_field(const std::array<double, 3>& field, const std::vector<double>& dq, const StorageReal* x,
                 const StorageReal* y, const StorageReal* z, double volume, bool with_forces,
                 std::array<std::vector<AccReal>, 3>& force, double* stress)
{
    if (field == std::array<double, 3>{})
        return 0.;
    // dq counts excess electrons. The net atomic charge is -dq. The
    // derivative through the overlap is already in the SCC pair gradient.
    double energy = 0.;
    double strain[6]{};
    for (std::size_t a = 0; a < dq.size(); ++a)
    {
        energy += dq[a] * field_shift(field, x[a], y[a], z[a]);
        if (with_forces)
        {
            for (int k = 0; k < 3; ++k)
                force[k][a] -= dq[a] * field[k];
        }
        if (stress)
            add_bond_strain({dq[a] * field[0], dq[a] * field[1], dq[a] * field[2]}, {x[a], y[a], z[a]}, strain);
    }
    if (stress)
    {
        for (int v = 0; v < 6; ++v)
            stress[v] -= strain[v] / volume;
    }
    return energy;
}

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

namespace
{

/// Real densities of one AO pair in one lattice image, summed over k.
/// A closed shell keeps its total density in the α half.
struct ImageDensity
{
    double pa = 0;
    double pb = 0;
    double wa = 0;
    double wb = 0;
    double p_im = 0;
    double w_im = 0;
};

/// Contraction of the converged Bloch densities with one real SK block.
class BlochContraction
{
  public:
    /// @param res Converged k-mesh solution, which must outlive this object.
    /// @param time_reversal True when `res.kpts` is the ±k-folded mesh.
    BlochContraction(const SccResult& res, bool time_reversal)
        : res_(res), conj_phase_(res.kpts.size()), check_imag_(res.kpts.size(), 1)
    {
        // κ ≡ −κ (mod 1) ⇔ every 2κ_d is an integer: those points have no
        // time-reversal partner, so their own imaginary part must vanish.
        for (std::size_t ik = 0; time_reversal && ik < res.kpts.size(); ++ik)
        {
            check_imag_[ik] = std::ranges::all_of(res.kpts[ik].frac,
                                                  [](double d) {
                                                      const double two_k = 2.0 * d;
                                                      return std::abs(two_k - std::nearbyint(two_k)) < 1e-12;
                                                  })
                                  ? 1
                                  : 0;
        }
    }

    /// Phases e^{−2πi κ·n_T} of the image T.
    void set_image(const LatVec& T)
    {
        for (std::size_t ik = 0; ik < conj_phase_.size(); ++ik)
            conj_phase_[ik] = std::conj(bloch_phase(res_.kpts[ik].frac, T.n0, T.n1, T.n2));
    }

    /// Add Σ_ij P̃^σ (∂H⁰ + ε^σ ∂S) − W̃^σ ∂S for each axis.
    void add_block(const linalg::RealMatrix (&dH0)[3], const linalg::RealMatrix (&dS)[3], int ia, int na, int ib,
                   int nb, double shift_a, double shift_b, double (&dE_dR)[3])
    {
        for (int i = 0; i < na; ++i)
        {
            for (int j = 0; j < nb; ++j)
            {
                const ImageDensity d = res_.unrestricted ? open_shell(ia + i, ib + j) : closed_shell(ia + i, ib + j);
                max_imag_ = std::max({max_imag_, std::abs(d.p_im), std::abs(d.w_im)});
                for (int k = 0; k < 3; ++k)
                {
                    const double dh = dH0[k](i, j);
                    const double ds = dS[k](i, j);
                    if (res_.unrestricted)
                    {
                        dE_dR[k] += d.pa * (dh + shift_a * ds) - d.wa * ds + d.pb * (dh + shift_b * ds) - d.wb * ds;
                    }
                    else
                    {
                        dE_dR[k] += d.pa * (dh + shift_a * ds) - d.wa * ds;
                    }
                }
            }
        }
    }

    /// @throws std::runtime_error if a k-sum left an imaginary part.
    void require_real() const
    {
        constexpr double kImagTol = 1e-9;
        if (max_imag_ > kImagTol)
        {
            throw std::runtime_error("DFTB2 multi-k: Bloch density k-sum did not reduce to a real force "
                                     "(max |Im| " +
                                     std::to_string(max_imag_) + " > " + std::to_string(kImagTol) +
                                     "); the ±k mesh is not time-reversal symmetric or P(k) is not "
                                     "Hermitian");
        }
    }

  private:
    [[nodiscard]] ImageDensity closed_shell(int mu, int nu) const
    {
        ImageDensity d;
        for (std::size_t ik = 0; ik < conj_phase_.size(); ++ik)
        {
            const double wk = res_.kpts[ik].weight;
            const Cplx zp = res_.Pk[ik](mu, nu) * conj_phase_[ik];
            const Cplx zw = res_.Wk[ik](mu, nu) * conj_phase_[ik];
            d.pa += wk * zp.real();
            d.wa += wk * zw.real();
            if (check_imag_[ik])
            {
                d.p_im += wk * zp.imag();
                d.w_im += wk * zw.imag();
            }
        }
        return d;
    }

    [[nodiscard]] ImageDensity open_shell(int mu, int nu) const
    {
        ImageDensity d;
        for (std::size_t ik = 0; ik < conj_phase_.size(); ++ik)
        {
            const double wk = res_.kpts[ik].weight;
            const Cplx zpa = res_.Pak[ik](mu, nu) * conj_phase_[ik];
            const Cplx zpb = res_.Pbk[ik](mu, nu) * conj_phase_[ik];
            const Cplx zwa = res_.Wak[ik](mu, nu) * conj_phase_[ik];
            const Cplx zwb = res_.Wbk[ik](mu, nu) * conj_phase_[ik];
            d.pa += wk * zpa.real();
            d.pb += wk * zpb.real();
            d.wa += wk * zwa.real();
            d.wb += wk * zwb.real();
            if (check_imag_[ik])
            {
                d.p_im += wk * (zpa.imag() + zpb.imag());
                d.w_im += wk * (zwa.imag() + zwb.imag());
            }
        }
        return d;
    }

    const SccResult& res_;
    std::vector<Cplx> conj_phase_;
    std::vector<char> check_imag_;
    double max_imag_ = 0;
};

} // namespace

void analytic_forces_kmesh(const SccResult& res, const std::vector<const DftbElementRow*>& el,
                           const std::vector<int>& ao0, const int* type, const StorageReal* x, const StorageReal* y,
                           const StorageReal* z, const cpu::Box& box, const internal::GammaLattice& gam,
                           const std::vector<double>& spin_w_ev, bool time_reversal, AccReal* fx, AccReal* fy,
                           AccReal* fz, bool want_forces, double* stress_voigt /* nullable, length 6 */)
{
    const auto& dq = res.dq;
    const int n_at = static_cast<int>(dq.size());

    // ε^σ_A = Σ_B γ_AB Δq_B ± W_A m_A, independent of k.
    std::vector<double> eps_at_a(dq.size());
    std::vector<double> eps_at_b(dq.size());
    for (int a = 0; a < n_at; ++a)
    {
        const double shift = gam.potential(dq, a);
        const double vs = res.unrestricted ? spin_w_ev[a] * res.spin[a] : 0.0;
        eps_at_a[static_cast<std::size_t>(a)] = shift + vs;
        eps_at_b[static_cast<std::size_t>(a)] = shift - vs;
    }

    // One SK block spans at most 4×4 AOs (s + p). Sizing this scratch by the
    // whole basis and re-zeroing it per pair-image made the force walk
    // O(N²·n_ao²): 141 MB of memset for every bond in a 1088-atom cell.
    // `set_block_derivative` assigns every element it reads back, so the
    // scratch needs neither the size nor the zeroing.
    constexpr int kSkBlock = 4;
    linalg::RealMatrix dH0[3] = {xt::zeros<double>({kSkBlock, kSkBlock}), xt::zeros<double>({kSkBlock, kSkBlock}),
                                 xt::zeros<double>({kSkBlock, kSkBlock})};
    linalg::RealMatrix dS[3] = {xt::zeros<double>({kSkBlock, kSkBlock}), xt::zeros<double>({kSkBlock, kSkBlock}),
                                xt::zeros<double>({kSkBlock, kSkBlock})};

    const auto images = lattice_images_for(box, el, gam.periodic());
    BlochContraction bloch(res, time_reversal);
    // ∂E/∂ε before the −1/Ω, in Voigt order.
    double dE_de[6] = {0, 0, 0, 0, 0, 0};

    for (int a = 0; a < n_at; ++a)
    {
        const auto& ea = *el[static_cast<std::size_t>(a)];
        const int ia = ao0[static_cast<std::size_t>(a)];
        const auto xa = static_cast<double>(x[a]);
        const auto ya = static_cast<double>(y[a]);
        const auto za = static_cast<double>(z[a]);
        for (int b = a + 1; b < n_at; ++b)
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
                if (r < 1e-12 || r > rcut)
                    continue;
                const double dir[3] = {dx / r, dy / r, dz / r};
                double F_a[3] = {0, 0, 0};

                bloch.set_image(T);
                internal::MioSketchPair{ea, eb}.set_block_derivative(dx, dy, dz, r, dH0, dS, 0, 0);

                double acc[3] = {0, 0, 0};
                bloch.add_block(dH0, dS, ia, na, ib, nb, shift_a, shift_b, acc);
                // Factor 2: the (b,a,−T) ordered twin of this block.
                for (int k = 0; k < 3; ++k)
                    F_a[k] += 2.0 * acc[k];

                // γ's gradient is Ewald-summed and lives in
                // `GammaLattice::add_gradient`, not in this SK walk.
                const double dErep_dr = pair_repulsive_dE_dr(type[a], type[b], r);
                for (int k = 0; k < 3; ++k)
                    F_a[k] += dErep_dr * dir[k];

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
        add_self_image_strain(el, ao0, type, images, eps_at_a, eps_at_b, dE_de,
                              [&](const LatVec& T, double r, const DftbElementRow& e, int ia, double shift_a,
                                  double shift_b, double (&dE_dT)[3]) {
                                  bloch.set_image(T);
                                  internal::MioSketchPair{e, e}.set_block_derivative(T.tx, T.ty, T.tz, r, dH0, dS, 0,
                                                                                     0);
                                  bloch.add_block(dH0, dS, ia, e.n_ao, ia, e.n_ao, shift_a, shift_b, dE_dT);
                              });
    }

    add_gamma_gradient(gam, dq, want_forces, fx, fy, fz, stress_voigt ? dE_de : nullptr);

    if (stress_voigt)
    {
        const double vol = box.volume();
        if (vol <= 0.0)
            throw std::runtime_error("DFTB2 multi-k: non-positive box volume for stress");
        for (int v = 0; v < 6; ++v)
            stress_voigt[v] = -dE_de[v] / vol;
    }

    bloch.require_real();
}

} // namespace ATV::cpu::semiempirical::internal::dftb2
