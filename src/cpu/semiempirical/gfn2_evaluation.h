/// @file src/cpu/semiempirical/gfn2_evaluation.h
/// @brief GFN2-xTB private evaluation state and orbital tiles.
#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/scf/internal/fixed_charge_dispersion.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"
#include "atomiverse/cpu/semiempirical/internal/scc_stages.h"
#include "atomiverse/cpu/semiempirical/scc_method.h"
#include "cpcmx.h"
#include "gfn2_lattice.h"
#include "gfn2_pairs.h"
#include "gfn_born.h"
#include "xtb_multipoles.h"
#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ATV::cpu::semiempirical
{
using basis_data::Gfn2ElementRow;
using Grad3 = std::array<double, 3>;
using Shell = internal::Gfn2Shell;

struct GFN2::SolveOut
{
    double energy_eh = 0;
    double residual = 0;
    int iterations = 0;
    internal::Strain strain{};
    std::span<const Grad3> grad; // ∇E [Eh/Bohr]; empty unless want_grad
};

/// One evaluation: the geometry's basis and integrals, the SCC steps on the
/// buffers of the method, and the gradient.
struct GFN2::Evaluation
{
    GFN2& m;
    Evaluation(GFN2& method, const Frame& frame) : m(method), n_at(frame.nlocal()), Z(nat)
    {
        std::copy_n(frame.span(kAtom_atomic_number).data(), n_at, Z.begin());
    }
    int n_at;
    std::size_t nat = static_cast<std::size_t>(n_at);

    std::vector<const Gfn2ElementRow*> el = std::vector<const Gfn2ElementRow*>(nat);
    std::vector<int> ao0 = std::vector<int>(nat + 1, 0);
    std::vector<int> sh0 = std::vector<int>(nat + 1, 0);
    int n_ao = 0;
    int n_sh = 0;
    int& n_paired = m.n_paired_;
    int& n_occ = m.n_occ_;
    int n_virt = 0;
    const double width_eh = m.boundary_ == DftbBoundary::cluster && m.electronic_temperature_ <= 0.1
                                ? 0.
                                : m.electronic_temperature_ * internal::Gfn1Filling::reference_kb_eh;
    std::vector<double> occupations;
    std::array<std::vector<double>, 2> spin_occupations;
    double entropy = 0.;
    std::vector<Grad3> xyz = std::vector<Grad3>(nat); ///< Positions [Bohr].
    std::vector<Shell> shells;
    std::vector<int> ao_shell;
    std::vector<int>& ao_atom = m.ao_atom_;
    std::vector<double> cn;
    std::vector<int> partners = std::vector<int>(m.provides_system_stress() ? 0 : nat * (nat - 1));
    std::vector<int> seen;
    internal::Gfn2Pairs molecule{xyz, el, partners};
    std::vector<internal::Image> dispersion_row;
    std::vector<internal::Gfn2Position> positions;
    struct Wrap
    {
        TagInt tag;
        internal::Gfn2Position original, wrapped;
    };
    std::vector<Wrap> wraps;

    // Sorting can change rows. A displacement while reusing the list
    // must take precedence over any saved wrap.
    const Wrap* matching_wrap(TagInt tag, const internal::Gfn2Position& position) const
    {
        const auto it = std::ranges::lower_bound(wraps, tag, {}, &Wrap::tag);
        return it != wraps.end() && it->tag == tag && position == it->wrapped ? &*it : nullptr;
    }

    // The private model owns its provider. FramePairs borrows it and stores
    // only positions and image owners, independently of the QM output frame.
    struct QmPairs
    {
        NeighborList<> neighbor;
        FramePairs pairs;

        QmPairs(const Frame& frame, double reach) : neighbor(reach, 0.), pairs(frame, neighbor) {}
    };
    std::optional<QmPairs> qm;
    Grad3 origin_bohr{};
    double field_shift = 0.; // F.R0 [Eh] for one electron
    std::vector<double> selfe;
    std::vector<double> hardness;
    std::vector<double> gam3;
    std::vector<double> n0sh;
    std::vector<double> gamma;
    /// Radii of the multipole damping and their slope in the coordination number.
    std::vector<double> r0;
    std::vector<double> dr0dcn;
    std::vector<int> Z;

    linalg::RealMatrix& S = m.overlap_;
    linalg::RealMatrix& H0 = m.core_;
    struct Channel
    {
        Channel(linalg::RealMatrix& coefficients, const std::vector<double>& filling)
            : orbitals(coefficients), weights(filling)
        {
        }
        linalg::RealMatrix& orbitals;
        const std::vector<double>& weights;
        int active = 0;
        linalg::RealMatrix fock, reference;
        linalg::RealVector energies;
    };
    Channel alpha_channel{m.alpha_, polarized() ? spin_occupations[0] : occupations};
    Channel beta_channel{m.beta_, spin_occupations[1]};
    linalg::RealMatrix difference;
    std::vector<double> spin_shift;
    [[nodiscard]] bool polarized() const { return m.spin_scale_ != 0.; }
    double spin_energy(std::span<const double> populations);
    linalg::RealMatrix& P = m.density_;
    std::vector<std::array<double, 3>>& dip = m.dip_;
    std::vector<std::array<double, 6>>& quad = m.quad_;
    std::vector<double>& dn_in = m.dn_in_;
    std::vector<double>& dn = m.dn_;
    std::vector<double>& vsh = m.vsh_;
    Moments& mom_in = m.input_;
    Moments& mom = m.output_;
    std::vector<double>& vq = m.vq_;
    std::vector<std::array<double, 3>>& vmu = m.vmu_;
    std::vector<std::array<double, 6>>& vth = m.vth_;
    std::vector<double>& dEdq_d4 = m.dEdq_d4_;

    /// SCC input: Δn, μ, Θ and (for separate orbitals) shell magnetizations.
    std::vector<double> x_in;
    static constexpr double local_residual = 0.1;
    double previous = 1.0;
    double update_dispersion = 0.0;
    double refresh = 0.0;
    bool predicting = false;

    std::optional<internal::GfnBorn> solvent;
    std::unique_ptr<internal::Conductor> conductor;
    bool screening = false;
    std::vector<Grad3> g;
    std::vector<double> dEdcn;

    struct Multipole
    {
        Grad3 field{};
        std::array<double, 6> hessian{};
    };
    std::unique_ptr<internal::Gfn2Lattice> lattice{};
    std::unique_ptr<scf::internal::LatticeDispersion> dispersion{};
    std::vector<Multipole> tensors{};
    static constexpr std::size_t wave_block = 256;
    std::vector<std::array<std::complex<double>, wave_block>> phases;
    internal::Strain strain{};
    double rep = 0;

    void lattice_positions(const Frame& frame);
    void periodic_geometry();
    template <bool derivative>
    void electrostatics();
    template <bool derivative>
    void reciprocal_block(std::span<const internal::Wave> waves, bool first);
    double periodic_aes(const Moments& q);
    template <bool derivative>
    void far_field(int a, int b, const Grad3& delta);
    void integral_pair(int ish, int jsh, const double* Ai, const double* Aj, bool onsite);
    void band_pair(int a, int b, const double* Ai, const double* Aj, double weight);
    void scatter(int a, int b, const Grad3& r, const Grad3& dg, double weight);
    static std::size_t U(int i) { return static_cast<std::size_t>(i); }
    [[nodiscard]] std::size_t pair_index(int mu, int nu) const { return static_cast<std::size_t>(mu) * n_ao + nu; }

    double angstrom = 1., charge_scale = 1., force_scale = 1.;
    internal::ChargeMixer mixer{m.mix_beta(), 6};
    double tolerance = 0;
    internal::SccResidual criterion{previous, tolerance};
    std::optional<Runtime> local;
    std::optional<Runtime::ScopedFrame> binding;
    SccDriver scc;
    void prepare(const BuildContext& ctx, std::size_t nsh, std::size_t nbf);
    SolveOut run(const LaunchContext& ctx, const LaunchContext& rows);
    SolveOut converge(const LaunchContext& ctx);
    void assign_basis();
    void molecular_positions(const Frame& frame);
    double coordination_numbers(const LaunchContext& rows, const Frame& frame);
    void shell_parameters();
    void integrals();
    [[nodiscard]] internal::Image molecular_image(int a, int b) const
    {
        Grad3 delta{};
        for (int d = 0; d < 3; ++d)
            delta[d] = xyz[a][d] - xyz[b][d];
        return {b, delta, internal::gfn2::dot3(delta.data(), delta.data())};
    }
    void molecular_geometry();
    /// E_AES + E_AXC and its partial derivatives in the multipoles.
    double aes_eval(const Moments& q);
    double add_field(const Moments& q);
    /// Shell populations Δn and multipoles of the density.
    void moments_of_density();
    void molecular_moments() const;
    /// Shell potential ∂E/∂Δn_l of the isotropic terms.
    void shell_potential(const std::vector<double>& populations);
    void pack();
    void unpack();
    void build_fock();
    void factor_overlap();
    void fill(Channel& channel);
    void diagonalize(Channel& channel, int columns);
    void diagonalize_channels(bool reference);
    template <bool Reverse = false, class Contract>
    void tiles(Contract contract) const;
    void predict(Channel& channel, int occupied);
    void thermal_response(Channel& channel);
    void shift(bool trial);
    void update_density();
    [[nodiscard]] double residual_of_step() const;
    void solve_density();
    double energy();
    void gradient();
    void add_band_gradient();
    void add_multipole_gradient();
};

/// Each tile spans the union of its shells' partner intervals. Outside
/// the tile the integrals and their gradients vanish, so neither P nor
/// W is needed there. A tile of r rows and width w costs O(r w n_occ).
template <bool Reverse, class Contract>
void GFN2::Evaluation::tiles(Contract contract) const
{
    constexpr int rows = 96;
    const int last = (n_ao - 1) / rows * rows;
    for (int offset = 0; offset < n_ao; offset += rows)
    {
        const int i = Reverse ? last - offset : offset;
        const int count = std::min(rows, n_ao - i);
        int lo = n_ao;
        int hi = 0;
        for (int j = i; j < i + count; ++j)
        {
            const auto& sh = shells[U(ao_shell[U(j)])];
            lo = std::min(lo, sh.partner_begin);
            hi = std::max(hi, sh.partner_end);
        }
        contract(i, count, lo, hi - lo);
    }
}

inline void GFN2::Evaluation::scatter(int a, int b, const Grad3& r, const Grad3& dg, double weight)
{
    for (int k = 0; k < 3; ++k)
    {
        g[a][k] += weight * dg[k];
        g[b][k] -= weight * dg[k];
    }
    if (lattice)
        internal::add_dyad(strain, dg, r, weight);
}
} // namespace ATV::cpu::semiempirical
