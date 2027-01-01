/// @file src/cpu/semiempirical/dftb2_workspace.h
/// @brief State of one DFTB2 method: SCC stages, buffers, predictor history.
#pragma once

#include "dftb2_gbsa.h"
#include "dftb2_hamiltonian.h"
#include "dftb2_onsite.h"
#include "dftb2_scc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/dispersion/dftd3_parameters.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_filling.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_kmesh.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_spin.h"
#include "atomiverse/cpu/semiempirical/internal/factored_orbitals.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"
#include "atomiverse/cpu/semiempirical/internal/scc_stages.h"
#include "atomiverse/cpu/semiempirical/scc_method.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

inline constexpr const char* kDftbSpinHowto = "; call set_spin(basis_data::kDftbSpinConstantsPbeHa)";

/// Retained iterates in the Anderson charge mixer (dimensionless).
inline constexpr int kSccMixDepth = 6;

/// Storage persists across launches. The first rejected iterate of each
/// geometry supplies the spectrum for its frozen charge response.
class TrialCharges
{
  public:
    void prepare(std::size_t nk, std::size_t bands, std::size_t atoms);
    void reset() { factored_ = false; }
    CplxMatrix* orbitals(std::size_t k) { return basis_.empty() || factored_ ? nullptr : &basis_[k]; }

    void screen(const Dftb2Filling& filling, double mu, const std::vector<std::vector<double>>& eps,
                const std::vector<int>& ao0, const GammaLattice& gam, const std::vector<double>& dq,
                std::vector<double>& dq_out);

  private:
    void factor(const Dftb2Filling& filling, double mu, const std::vector<std::vector<double>>& eps,
                const std::vector<int>& ao0, const GammaLattice& gam);

    std::vector<CplxMatrix> basis_;
    CplxMatrix scaled_, left_, right_;
    linalg::RealMatrix response_, lu_;
    std::vector<double> slope_, factors_;
    std::vector<int> pivots_;
    bool factored_ = false;
};

/// Converged solution of the 3ob charge loop.
struct Scc3obResult
{
    double energy_ha = 0;
    /// Σ_i n_i ε_i [Ha], the band energy.
    double e_band_ha = 0;
    /// ½ Σ_AB γ_AB Δq_A Δq_B [Ha], the SCC energy.
    double e_scc_ha = 0;
    /// Pair repulsive sum [Ha].
    double e_rep_ha = 0;
    double residual = 0;
    int iterations = 0;
    const linalg::RealMatrix* C = nullptr;
    const linalg::RealVector* eps = nullptr;
    int n_occ = 0;
};

} // namespace ATV::cpu::semiempirical::internal::dftb2

namespace ATV::cpu::semiempirical
{

struct DFTB2::Workspace
{
    using Base = cpu::Driver<ATV::scc::Phase>;
    DFTB2* owner;
    std::optional<GBSA> solvent;
    internal::dftb2::ReactionField reaction;
    std::vector<double> solvent_dq; // Atomic totals when the SCC variables are shell populations.
    const double* mio_atomic_shift(const std::vector<double>& dq, const double* probe_shift);
    double e_gb = 0., e_surface = 0.;
    void add_solvation(const Frame& frame, bool want_forces, bool want_stress);
    gpw::AtmWorkspace atm;
    gpw::D3PeriodicWorkspace periodic_d3;
    const dispersion::D3Params* dispersion_params = nullptr;
    void prepare_dispersion(const Frame& frame)
    {
        if (!owner->d3())
            return;
        const DftbD3 d3 = *owner->d3();
        // The compact table lacks C and N. Complete the ordered SK pairs once
        // from the full reference states.
        static const auto params = [] {
            dispersion::D3Params p;
            const auto& ref = gpw::d3_molecular_reference();
            for (int a : {1, 6, 7, 8})
            {
                p.rcov[a] = ref.rcov[a];
                p.r2r4[a] = ref.r2r4[a];
                for (int b : {1, 6, 7, 8})
                {
                    auto& references = p.c6ab[a][b];
                    references.clear();
                    for (int i = 0; i < ref.reference_count[a]; ++i)
                    {
                        for (int j = 0; j < ref.reference_count[b]; ++j)
                        {
                            references.push_back(
                                {ref.c6[a][b][7 * i + j], ref.reference_cn[a][i], ref.reference_cn[b][j]});
                        }
                    }
                }
            }
            return p;
        }();
        double heights[3]{};
        if (d3.periodic)
        {
            const Box box = cell_in_angstrom(frame);
            for (int a = 0; a < 3; ++a)
            {
                heights[a] = box.face_height(a) * units::kAngstromInBohr;
                if (!box.periodic()[a] || !(heights[a] > 0) || !std::isfinite(heights[a]))
                    throw std::invalid_argument("DFTB2 D3 requires a finite fully periodic cell");
            }
            periodic_d3.resize(frame.nlocal());
        }
        if (d3.three_body)
        {
            atm.resize(frame.nlocal(), d3.periodic ? heights : nullptr,
                       std::min(40., d3.cutoff * units::kAngstromInBohr));
        }
        dispersion_params = &params;
    }

    std::optional<internal::Gfn1Filling> filling;
    std::optional<internal::Dftb2Filling> periodic_filling;
    internal::dftb2::TrialCharges trial;
    // Standalone geometry and potentials must survive the caller changing its Frame.
    std::optional<Frame> band_frame;
    std::vector<double> band_charge_ev, band_spin_ev;
    void freeze_bands(const Frame& frame, const internal::GammaLattice& gamma);
    std::vector<double> scaled;
    std::vector<double> spin_occupations;
    double spin_entropy = 0;
    int pairs = -1;
    template <class Lookup>
    void prepare_filling(const Frame& frame, Lookup lookup)
    {
        int n = 0;
        double electrons = -static_cast<double>(owner->charge_);
        const auto species = frame.span(kAtom_atomic_number);
        for (int a = 0; a < frame.nlocal(); ++a)
        {
            const auto& element = lookup(species[a]);
            if (n > std::numeric_limits<int>::max() - element.n_ao)
                throw std::runtime_error("DFTB2: orbital count out of range");
            n += element.n_ao;
            electrons += element.n_val;
        }
        if (electrons < 0 || electrons > 2. * n || electrons > std::numeric_limits<int>::max())
            throw std::runtime_error("DFTB2: electron count outside orbital capacity");
        const int occupied = internal::dftb2::resolve_occupancy(electrons, owner->multiplicity_).n_alpha;
        if (occupied > n)
            throw std::runtime_error("DFTB2: alpha electron count exceeds orbital capacity");
        if (owner->electronic_temperature_ > 0 && owner->boundary_ == DftbBoundary::lattice)
        {
            if (!periodic_filling || periodic_filling->bands() != n)
            {
                // At Gamma the Pulay contraction can need every band as the geometry changes.
                if (owner->k_points_.is_gamma_only())
                    scaled.reserve(static_cast<std::size_t>(n) * n);
                periodic_filling.emplace(owner->k_points_, n, owner->electronic_temperature_ * units::kB_ev_per_k);
            }
            if (!owner->k_points_.is_gamma_only() && occupied > 0 && occupied < n)
            {
                trial.prepare(periodic_filling->points().size(), n, frame.nlocal());
            }
            else
            {
                trial = {};
            }
            owner->occupations_.reserve(periodic_filling->occupations().size());
            return;
        }
        if (owner->electronic_temperature_ > 0 &&
            (!filling || pairs != occupied || filling->occupations().size() != static_cast<std::size_t>(n)))
        {
            filling.emplace(n, occupied,
                            internal::Gfn1Filling::HartreeWidth{owner->electronic_temperature_ * units::kB_ev_per_k /
                                                                units::kHartreeInEv});
        }
        pairs = occupied;
    }
    // Return the number of contributing columns retained for the Pulay term.
    int spin_density(linalg::RealMatrix& h, linalg::RealVector& spectrum, linalg::RealMatrix& density, int count,
                     int offset);
    void restricted_density(int n, int occupied, double to_ha)
    {
        if (periodic_filling)
        {
            periodic_filling->set_spectrum(0, {eps.data(), eps.size()});
            periodic_filling->fill(occupied);
            const int active = periodic_filling->active_columns(0);
            eigen->backtransform(H, active);
            periodic_filling->scale_columns(0, H);
            internal::build_density(H, n, active, 2., P);
        }
        else if (filling)
        {
            filling->fill(eps, to_ha);
            eigen->backtransform(H, filling->active_columns());
            filling->density(H, P, false);
        }
        else
        {
            // TD-DFTB consumes the virtual orbitals too.
            const bool occupied_only =
                owner->sk_set_ != DftbSkSet::MioSketch || onsite || solvent || owner->shell_resolved_scc_;
            eigen->backtransform(H, occupied_only ? occupied : n);
            internal::build_density(H, n, occupied, 2., P);
        }
    }
    std::array<std::vector<AccReal>, 3> force;
    std::array<std::vector<StorageReal>, 3> probe_positions;
    void copy_positions(const Frame& frame)
    {
        const int n = frame.nlocal();
        for (auto& axis : probe_positions)
            axis.resize(n);
        const auto x = frame.span(kAtom_x);
        const auto y = frame.span(kAtom_y);
        const auto z = frame.span(kAtom_z);
        for (int i = 0; i < n; ++i)
        {
            double a = x[i];
            double b = y[i];
            double c = z[i];
            if (owner->boundary_ == DftbBoundary::lattice)
                frame.box.wrap_into(a, b, c, nullptr);
            probe_positions[0][i] = static_cast<StorageReal>(a);
            probe_positions[1][i] = static_cast<StorageReal>(b);
            probe_positions[2][i] = static_cast<StorageReal>(c);
        }
    }
    std::vector<int> predictor_species;
    std::vector<double> shell_in, shell_out;
    // Charge sites and spin sites need not have the same resolution.
    std::vector<int> charge_offsets;
    std::vector<double> reference, hubbard, shell_dq;
    [[nodiscard]] std::size_t charge_count() const
    {
        return owner->shell_resolved_scc_ ? reference.size() : spin_species.size();
    }
    // Fixed slots of [charge fluctuations, active spins], newest weight first.
    std::vector<double> weights, history, prediction, accepted;
    std::size_t next = 0, recorded = 0;
    std::optional<internal::ShellSpin> shells;
    double residual = 0, tolerance = 0;
    int budget = -1;
    std::array<internal::SccStep, 5> stages;
    internal::SccResidual criterion;

    explicit Workspace(DFTB2& method)
        : owner(&method), stages{{{ATV::scc::Phase::shift, "scc_shift", {}},
                                  {ATV::scc::Phase::diagonalize, "scc_diagonalize", {}},
                                  {ATV::scc::Phase::charges, "scc_charges", {}},
                                  {ATV::scc::Phase::mix, "scc_mix", {}},
                                  {ATV::scc::Phase::check, "scc_check", {}}}},
          criterion(residual, tolerance)
    {
        for (int i = 0; i < 5; ++i)
            owner->on(static_cast<ATV::scc::Phase>(i)).add_ref(stages[i]);
        owner->add_criterion_ref(criterion);
    }

    struct LcDensity
    {
        std::vector<int> offsets, element, seen;
        std::vector<double> reference, input, output;
        linalg::RealMatrix gamma, long_range, delta, product, exchange;
    };
    std::optional<LcDensity> lc;
    void prepare_lc(const Frame& frame);
    double assemble_lc(const Frame& frame, const LaunchContext* mounted, const PairList& list, LcDensity& state);
    double launch_lc(const Frame& frame, const LaunchContext* context, internal::dftb2::EnergyTerms& terms,
                     Runtime* host, bool forces, bool stress);

    std::optional<internal::dftb2::OnsiteBlocks> onsite;
    // Independent thermal spin populations introduce additional slowly
    // relaxing modes. Retain more charge/spin residuals for their coupled
    // Anderson solve. The mixer drops linearly dependent history itself.
    internal::ChargeMixer mixer{
        0.3, owner->multiplicity_ > 1 && owner->electronic_temperature_ > 0 ? 24 : internal::dftb2::kSccMixDepth};

    // Gamma-point scientific buffers survive geometries and SCC iterations.
    // H0 and S are rebuilt for each geometry. Only the dimensions of
    // the scratch matrices and solvers matter when atoms change order.
    int gamma_atoms = 0;
    linalg::RealMatrix H0, S, H, Hb, P, Pb;
    std::unique_ptr<internal::FactoredOrbitals> eigen;
    linalg::RealVector eps, eps_beta;
    std::vector<double> ps_diag, ps_diag_beta, shift_a, shift_b;
    std::vector<double> mix_in, mix_out;

    std::vector<const basis_data::Dftb3obElement*> elements_3ob;
    std::vector<int> offsets_3ob;
    std::array<std::vector<double>, 3> coordinates_3ob;
    std::optional<internal::GammaLattice> gamma_3ob;
    [[nodiscard]] const basis_data::Dftb3obElement& sk_element(int z) const
    {
        const auto* tables = owner->imported_set();
        return tables ? tables->element(z) : internal::element_3ob(z);
    }
    linalg::RealMatrix block_h, block_s, molecular_gamma;
    std::optional<internal::ForceScratch3ob> force_3ob;
    std::vector<double> dV; // Atomic shifts for 3ob, molecular GBSA or the mio +U response.

    static Box cell_in_angstrom(const Frame& frame);
    std::optional<internal::Dftb3KMesh> mesh_3ob;
    void prepare_mesh_3ob(const Box& box);
    void prepare_3ob(const Frame& frame);
    void prepare_force_3ob(const Frame& frame)
    {
        if (owner->sk_set_ == DftbSkSet::MioSketch || frame.nlocal() == 0)
            return;
        const int orbitals = offsets_3ob.back();
        if (!force_3ob || !force_3ob->fits(orbitals, pairs))
            force_3ob.emplace(orbitals, pairs);
    }

    bool has_d_shell = false;
    std::vector<int> spin_species;
    std::vector<double> atomic_w;

    void prepare_spin(const Frame& frame)
    {
        spin_species.clear();
        const auto* numbers = frame.span(kAtom_atomic_number).data();
        has_d_shell = owner->sk_set_ == DftbSkSet::MioSketch &&
                      std::any_of(numbers, numbers + frame.nlocal(), [](int z) { return z == 15 || z == 16; });
        if (has_d_shell && (owner->boundary_ != DftbBoundary::cluster || owner->shell_resolved_scc_ || owner->onsite_ ||
                            (owner->multiplicity_ > 1 && owner->shell_resolved_spin_)))
        {
            throw std::invalid_argument(
                "DFTB2: mio P and S need boundary=cluster, atomic SCC and atomic spin without on-site correction");
        }
        if (owner->shell_resolved_scc_ || has_d_shell)
        {
            reference.clear();
            hubbard.clear();
            charge_offsets.assign(1, 0);
            for (int a = 0; a < frame.nlocal(); ++a)
            {
                const auto& el = internal::dftb2::element_row(numbers[a]);
                reference.push_back(!owner->shell_resolved_scc_ || el.n_ao == 1 ? el.n_val : 2.);
                hubbard.push_back(el.hubbard_u);
                if (owner->shell_resolved_scc_ && el.n_ao > 1)
                {
                    reference.push_back(el.n_val - 2.);
                    hubbard.push_back(el.hubbard_p);
                }
                charge_offsets.push_back(static_cast<int>(reference.size()));
            }
            shell_dq.resize(reference.size());
            owner->last_shell_populations_.reserve(reference.size());
        }
        prepare_basis(frame);
        if (solvent)
        {
            reaction.reserve(frame.nlocal());
            dV.resize(frame.nlocal());
            if (owner->shell_resolved_scc_)
                solvent_dq.resize(frame.nlocal());
        }
        if (owner->sk_set_ != DftbSkSet::MioSketch && frame.nlocal() > 0)
        {
            prepare_filling(frame, [this](int z) -> const auto& { return sk_element(z); });
            prepare_3ob(frame);
        }
        // A failed filling or spin-table check must not cache this species order.
        spin_species.assign(numbers, numbers + frame.nlocal());
        prepare_predictor();
    }

    void prepare_predictor()
    {
        if (weights.empty())
            return;
        const auto n = spin_species.size();
        predictor_species.reserve(n);
        const auto size = charge_count() + (shells ? shell_in.size() : n);
        prediction.resize(size);
        accepted.resize(size);
        // A failed solve on a smaller system must not truncate valid history.
        if (history.size() < size * weights.size())
            history.resize(size * weights.size());
    }

    void prepare_basis(const Frame& frame)
    {
        const int n = frame.nlocal();
        if (owner->has_hubbard_u() && owner->boundary_ == DftbBoundary::lattice)
            dV.resize(n);
        const auto* species = frame.span(kAtom_atomic_number).data();
        if (owner->multiplicity_ == 1 || !owner->shell_resolved_spin_)
            shells.reset();
        if (owner->multiplicity_ == 1)
        {
            if (owner->electronic_temperature_ > 0 && n > 0 && owner->sk_set_ == DftbSkSet::MioSketch)
            {
                prepare_filling(frame, internal::dftb2::element_row);
            }
            owner->occupations_.reserve((has_d_shell ? 9 : 4) * static_cast<std::size_t>(n));
            if (owner->range_separation_ && n > 0)
                prepare_lc(frame);
            if (owner->onsite_)
            {
                if (!onsite)
                    onsite.emplace();
                onsite->prepare({species, static_cast<std::size_t>(n)}, *owner->onsite_);
                mixer.reset(onsite->packed_size(), owner->mix_beta());
            }
            atomic_w.assign(n, 0.0);
            return;
        }
        if (owner->spin_w_ha_.empty())
        {
            throw std::invalid_argument(std::string("DFTB2: an open shell needs spin constants") +
                                        internal::dftb2::kDftbSpinHowto);
        }
        if (owner->electronic_temperature_ > 0)
        {
            std::size_t orbitals = 0;
            for (int a = 0; a < n; ++a)
                orbitals += internal::dftb2::element_row(species[a]).n_ao;
            spin_occupations.resize(2 * orbitals);
            owner->occupations_.reserve(2 * orbitals);
            scaled.reserve(orbitals * orbitals);
        }
        if (!owner->shell_resolved_spin_)
        {
            internal::collapse_spin_w_ev(owner->spin_w_ha_, {species, static_cast<std::size_t>(n)}, atomic_w);
            return;
        }
        // Refill in current row order, retaining all capacity on permutation.
        if (!shells)
            shells.emplace();
        shells->offset.resize(1);
        shells->ao_shell.clear();
        shells->w_ev.clear();
        for (int a = 0; a < n; ++a)
        {
            const int nao = owner->sk_set_ != DftbSkSet::MioSketch ? sk_element(species[a]).n_ao
                                                                   : internal::dftb2::element_row(species[a]).n_ao;
            shells->append(species[a], nao, owner->spin_w_ha_);
        }
        owner->last_spin_.reserve(n);
        shell_in.resize(shells->shift.size());
        shell_out.resize(shell_in.size());
        if (owner->sk_set_ == DftbSkSet::MioSketch)
            prepare_gamma(n, static_cast<int>(shells->ao_shell.size()), true);
    }

    void prepare_gamma(int n_at, int n_ao, bool unrestricted)
    {
        const std::size_t spins = unrestricted ? (shells ? shells->shift.size() : n_at) : 0;
        const auto charges = owner->shell_resolved_scc_ ? reference.size() : static_cast<std::size_t>(n_at);
        const bool same = mix_in.size() == charges + spins && eigen && gamma_atoms == n_at &&
                          H0.shape(0) == static_cast<std::size_t>(n_ao) && (eps_beta.size() != 0) == unrestricted;
        if (same)
            return;
        // Publish the identity last so an allocation failure is retryable.
        gamma_atoms = 0;
        eigen = std::make_unique<internal::FactoredOrbitals>(n_ao);
        const auto nao = static_cast<std::size_t>(n_ao);
        eps.resize({nao});
        eps_beta.resize({unrestricted ? nao : 0});
        for (auto* matrix : {&H0, &S, &H, &P})
            matrix->resize({nao, nao});
        if (unrestricted)
        {
            Hb.resize({nao, nao});
            Pb.resize({nao, nao});
        }
        ps_diag.resize(nao);
        ps_diag_beta.resize(unrestricted ? nao : 0);
        if (owner->sk_set_ != DftbSkSet::MioSketch)
            dV.resize(n_at);
        shift_a.resize(nao);
        shift_b.resize(unrestricted ? nao : 0);
        mix_in.resize(charges + spins);
        mix_out.resize(mix_in.size());
        gamma_atoms = n_at;
    }

    void set_residual(double value) { residual = value; }

    /// Extrapolate the charge guess from the recorded states.
    void predict();
    /// Keep the converged state of this launch.
    void accept(const std::vector<double>& dq, const std::vector<double>& spins);
    /// Add the kept state to the history, corrected if it had a guess.
    void record(bool predicted);
    [[nodiscard]] double hubbard_energy(const Frame& f, const std::vector<double>& dq) const;
    [[nodiscard]] double hubbard_field(const Frame& f, const std::vector<double>& dq);
    void hubbard_forces(const Frame& f, const std::vector<double>& spin_w_ev, Runtime* host,
                        const PairList* neighbors = nullptr);
    double finish_dispersion(Frame& f, bool want_forces, bool want_stress, const LaunchContext* context);
    double add_d3(Frame& f, const DftbD3& d3, bool want_forces, bool want_stress, const LaunchContext* image_ctx);
    void require_finite(bool want_forces, bool want_stress) const;

    template <class Shift, class Diagonalize, class Charges, class Accept, class Mix>
    SccOutcome solve(Runtime* host, int max_iter, double tol, Shift&& shift, Diagonalize&& diagonalize,
                     Charges&& charges, Accept&& accept, Mix&& mix)
    {
        if (max_iter < 0 || !std::isfinite(tol) || !(tol > 0.0))
            throw std::invalid_argument("DFTB2: invalid SCC budget or tolerance");
        if (budget >= 0)
            max_iter = std::min(max_iter, budget);
        tolerance = tol;
        residual = std::numeric_limits<double>::infinity();
        auto start = [&] {
            residual = std::numeric_limits<double>::infinity();
            shift();
        };
        auto finish = [&] {
            if (criterion.accepts())
            {
                accept();
            }
            else
            {
                mix();
            }
        };
        // reference_wrapper keeps the temporary physics closures on this call's
        // stack. The method's stage objects and Plan persist across solves.
        stages[0].set_step(std::ref(start));
        stages[1].set_step(std::ref(diagonalize));
        stages[2].set_step(std::ref(charges));
        stages[3].set_step(std::ref(finish));
        Frame scratch;
        bool standalone = false;
        bool temporary_plan = false;
        auto release = [&] {
            if (temporary_plan)
                host->destroy_plan(owner->plan());
            if (standalone)
                owner->teardown_pass();
            for (auto& stage : stages)
                stage.set_step({});
        };
        const ATV::detail::ScopeExit on_exit(release);
        if (!host)
        {
            owner->setup_pass(scratch);
            standalone = true;
            host = owner->backend_.get();
        }
        else if (host != owner->attached_runtime_)
        {
            temporary_plan = true;
            host->build_plan(owner->plan());
        }
        const auto iterations =
            static_cast<int>(static_cast<Base&>(*owner).run_nested(host->context(), host->frame(), max_iter));
        return {iterations, residual, owner->converged()};
    }

    double charge_residual(const internal::GammaLattice& gam, const std::vector<const basis_data::DftbElementRow*>& el,
                           const std::vector<int>& ao0, const std::vector<double>& dq, std::vector<double>& output,
                           bool unrestricted) const;
    double spin_residual(const std::vector<int>& ao0, const std::vector<double>& mspin,
                         std::vector<double>& output) const;
    internal::dftb2::SccResult scc_energy_restricted(int n_at, int n_ao, int n_occ,
                                                     const std::vector<const basis_data::DftbElementRow*>& el,
                                                     const std::vector<int>& ao0, const int* type, const StorageReal* x,
                                                     const StorageReal* y, const StorageReal* z, const cpu::Box& box,
                                                     const internal::GammaLattice& gam, double tol, int max_iter,
                                                     double mix_beta, const double* dq_guess, Runtime* host = nullptr,
                                                     const double* probe_shift = nullptr);
    internal::dftb2::SccResult scc_energy_restricted_kmesh(
        int n_at, int n_ao, int n_occ, const std::vector<const basis_data::DftbElementRow*>& el,
        const std::vector<int>& ao0, const int* type, const StorageReal* x, const StorageReal* y, const StorageReal* z,
        const cpu::Box& box, const internal::GammaLattice& gam, double tol, int max_iter, double mix_beta,
        const double* dq_guess, const ATV::electronic::MonkhorstPack& k_points, Runtime* host = nullptr,
        internal::dftb2::BlochOrbitals* orbitals = nullptr);
    internal::dftb2::SccResult scc_energy_unrestricted(
        int n_at, int n_ao, int n_alpha, int n_beta, const std::vector<const basis_data::DftbElementRow*>& el,
        const std::vector<int>& ao0, const int* type, const StorageReal* x, const StorageReal* y, const StorageReal* z,
        const cpu::Box& box, const internal::GammaLattice& gam, double tol, int max_iter, double mix_beta,
        const double* dq_guess, const double* spin_guess, const std::vector<double>& spin_w_ev, Runtime* host = nullptr,
        const double* probe_shift = nullptr);
    internal::dftb2::SccResult scc_energy_unrestricted_kmesh(
        int n_at, int n_ao, int n_alpha, int n_beta, const std::vector<const basis_data::DftbElementRow*>& el,
        const std::vector<int>& ao0, const int* type, const StorageReal* x, const StorageReal* y, const StorageReal* z,
        const cpu::Box& box, const internal::GammaLattice& gam, double tol, int max_iter, double mix_beta,
        const double* dq_guess, const double* spin_guess, const ATV::electronic::MonkhorstPack& k_points,
        const std::vector<double>& spin_w_ev, Runtime* host = nullptr);
    internal::dftb2::SccResult scc_total(int n_at, int n_ao, const internal::dftb2::Occupancy& occ,
                                         const std::vector<const basis_data::DftbElementRow*>& el,
                                         const std::vector<int>& ao0, const int* type, const StorageReal* x,
                                         const StorageReal* y, const StorageReal* z, const cpu::Box& box,
                                         const internal::GammaLattice& gam, double tol, int max_iter, double mix_beta,
                                         const double* dq_guess, const double* spin_guess,
                                         const ATV::electronic::MonkhorstPack& k_points,
                                         const std::vector<double>& spin_w_ev, Runtime* host = nullptr,
                                         const double* probe_shift = nullptr);
    void store_mio_populations(const internal::dftb2::SccResult& res, bool displaced, std::vector<double>& out_dq,
                               std::vector<double>& out_spin);
    double launch_mio(const cpu::Frame& f, double tol, int max_iter, double mix_beta, bool with_forces,
                      bool with_stress, int charge, int multiplicity, const ATV::electronic::MonkhorstPack& k_points,
                      bool periodic, double ewald_cutoff, double ewald_accuracy, const double* dq_guess,
                      const double* spin_guess, const std::vector<double>& spin_w_ev, std::vector<double>& out_dq,
                      std::vector<double>& out_spin, std::array<double, 6>& out_stress, double& out_residual,
                      int& out_iterations, internal::dftb2::EnergyTerms& out_terms, Runtime* host = nullptr,
                      const std::array<std::vector<StorageReal>, 3>* positions = nullptr,
                      const PairList* neighbors = nullptr);
    [[nodiscard]] double eigenvalue_sum_3ob(int n_alpha, int n_beta) const;
    double assemble_periodic_3ob(const internal::DftbImages& images);
    double assemble_3ob(const internal::DftbImages* images, const PairList* molecule = nullptr);
    void potentials_3ob();
    [[nodiscard]] double magnetic_shift_3ob(int a, int i) const;
    void shift_3ob();
    void populations_3ob();
    double spin_energy_3ob();
    internal::dftb2::Scc3obResult scc_3ob(int n_occ, double tol, int max_iter, double mix_beta, Runtime* host,
                                          const internal::DftbImages* images, const double* guess,
                                          const PairList* molecule = nullptr);
    void open_shell_force_densities_3ob(internal::ForceScratch3ob& scratch);
    double launch_3ob(const cpu::Frame& f, double tol, int max_iter, double mix_beta, bool with_forces,
                      bool with_stress, std::vector<double>& out_dq, std::array<double, 6>& out_stress,
                      double& out_residual, int& out_iterations, internal::dftb2::EnergyTerms& out_terms, Runtime* host,
                      const internal::DftbImages* images, const double* guess, const PairList* molecule = nullptr);
};

} // namespace ATV::cpu::semiempirical
