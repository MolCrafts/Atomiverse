/// @file src/cpu/semiempirical/dftb2_forces_kmesh.cpp
/// @brief Bloch density contractions, forces and cell stress for DFTB2 on a mio k mesh.
#include "dftb2_forces.h"
#include "dftb2_forces_common.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/cpu/semiempirical/internal/mio_sk_block.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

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
