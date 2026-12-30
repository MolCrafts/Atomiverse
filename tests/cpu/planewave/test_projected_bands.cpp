#include "atomiverse/cpu/planewave/projected_bands.h"

#include "atomiverse/cpu/planewave/internal/pw_final_state.h"
#include "support/reference.h"

#include <algorithm>
#include <array>
#include <gtest/gtest.h>
#include <numeric>
#include <span>

namespace ATV::cpu::pw
{
namespace
{
// Input only: certified FinalBandState blocks immediately before projection
// at 62802b93f8 (PZ81, 15 Ry, 32^3, mixing 0.4, tolerance 1e-9, max_iter 200).
// Each case starts with energy [Ha] and -TS [Ry]. Each spin/k block has
// ng, then per band epsilon [Ha], f and complex coefficients in Miller order.
// Equal-energy G shells need not have the same sort order across platforms.
void read_block(atv_test::Reference& input, const internal::GVectorList& modes, std::size_t bands,
                internal::FinalBandBlock& block)
{
    std::size_t ng{};
    input(ng);
    ASSERT_EQ(ng, modes.g.size());
    std::vector<std::size_t> order(ng);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::sort(order, {}, [&](std::size_t j) { return std::array{modes.h[j], modes.k[j], modes.l[j]}; });
    block.coefficients.resize({bands, ng});
    block.epsilon_ha.resize(bands);
    block.occupations.resize(bands);
    for (std::size_t b = 0; b < bands; ++b)
    {
        input(block.epsilon_ha[b], block.occupations[b]);
        for (const auto g : order)
        {
            double re{};
            double im{};
            input(re, im);
            block.coefficients(b, g) = {re, im};
        }
    }
}

void check_block(const ProjectedBandsResult& result, std::size_t s, std::size_t k, bool diamond,
                 std::span<const std::array<double, 10>> pins, std::array<double, 2>& totals)
{
    const auto nb = pins.size();
    for (std::size_t b = 0; b < nb; ++b)
    {
        EXPECT_NEAR(result.eigenvalues_ha(s, k, b), pins[b][0], 1e-5);
        EXPECT_NEAR(result.occupations(s, k, b), pins[b][1], 1e-4);
    }
    // Only Si Gamma bands 2–4 are degenerate (spread <= 1e-6 Ry).
    // Trace that subspace at fixed spin, k, site and harmonic.
    for (std::size_t a = 0; a < 8; ++a)
    {
        for (std::size_t b = 0; b < nb;)
        {
            const auto end = diamond && b == 1 ? nb : b + 1;
            double actual = 0;
            double expected = 0;
            for (; b < end; ++b)
            {
                actual += result.weights(s, k, b, a);
                expected += pins[b][2 + a];
                totals[a / 4] += result.k_weights[k] * result.occupations(s, k, b) * result.weights(s, k, b, a);
            }
            EXPECT_NEAR(actual, expected, 1e-4) << "orbital " << a << ", last band " << end;
        }
    }
}
} // namespace

TEST(ProjectedBands, ProjectBandsMatchesOrbitalWeightsAndSitePopulations)
{
    // Quantum ESPRESSO 7.6 pw.x + projwfc.x, potentials and cells below.
    // PZ, 15/60 Ry, 32^3, nosym, noinv, conv_thr=1d-12 Ry, diago_full_acc,
    // mixing_beta=0.4. Gamma fixed nbnd=4 for Si and SiAl (tot_magnetization=1).
    // Displaced Si: Fermi-Dirac width 0.04 Ry, nbnd=8, equal weights at ±(1/4,0,0).
    // data-file-schema.xml: total_energy/etot [Ha], pw.x smearing contrib. [Ry].
    // Rows by case/spin/k/band: eigenvalue [Ha], f including spin, then eight
    // |ATOMIC_WFC|² from atomic_proj.xml (lsym=false, diag_basis=false).
    // Site totals use XML k weights and occupations.
    const auto pins = atv_test::Reference::load<std::array<std::array<double, 10>, 28>>("pw_projected_bands");
    atv_test::Reference input("pw_projection_inputs");
    enum class Filling
    {
        Fixed,
        FermiDirac,
        Collinear
    };
    struct Case
    {
        Filling filling;
        double energy;
        std::vector<double> populations;
    };
    const Case cases[] = {
        {Filling::Fixed, -7.301848570787628, {3.8826108529, 3.8826057071}},
        {Filling::FermiDirac, -7.669716870750909, {3.9426033234, 3.9426033041}},
        {Filling::Collinear, -5.493519580503685, {2.8242480962, 1.0327804063, 1.9824747270, 0.9264833165}}};
    std::size_t offset = 0;
    for (const auto& sample : cases)
    {
        SCOPED_TRACE(offset);
        const bool spin = sample.filling == Filling::Collinear;
        const bool smeared = sample.filling == Filling::FermiDirac;
        const bool diamond = !spin && !smeared;
        const std::size_t ns = spin ? 2 : 1;
        const std::size_t nk = smeared ? 2 : 1;
        const std::size_t nb = smeared ? 8 : 4;
        Frame frame(2);
        auto cell = Mat3::cubic(0);
        cell(0, 1) = cell(0, 2) = cell(1, 0) = cell(1, 2) = cell(2, 0) = cell(2, 1) = 2.715;
        frame.box.set_cell(cell);
        frame.span(kAtom_atomic_number)[0] = 14;
        frame.span(kAtom_atomic_number)[1] = spin ? 13 : 14;
        frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
        frame.span(kAtom_x)[1] = diamond ? 1.3575 : 1.4375;
        frame.span(kAtom_y)[1] = 1.3575;
        frame.span(kAtom_z)[1] = diamond ? 1.3575 : 1.3075;
        std::vector<std::shared_ptr<const electronic::NormConservingPotential>> providers;
        providers.push_back(std::make_shared<UpfPseudopotential>(atv_test::data_path("pw/Si_lda_nc.upf").string()));
        if (spin)
            providers.push_back(std::make_shared<UpfPseudopotential>(atv_test::data_path("pw/Al_pz_nc.upf").string()));
        internal::PWSetup setup;
        internal::PWWorkspace workspace;
        internal::setup_pw_problem(frame, providers, 15, {{smeared ? 2 : 1, 1, 1}, false, false}, setup, workspace,
                                   {32, 32, 32});
        internal::FinalBandState state;
        input(state.reference_result.energy_ha, state.reference_result.e_entropy);
        state.reference_result.converged = true;
        ASSERT_EQ(setup.mesh.gv_k.size(), nk);
        for (std::size_t s = 0; s < ns; ++s)
        {
            for (std::size_t k = 0; k < nk; ++k)
            {
                auto& block = state.local_blocks.emplace_back();
                block.spin = static_cast<int>(s);
                block.ik = static_cast<int>(k);
                block.k_weight = setup.mesh.kg.weights[k];
                ASSERT_NO_FATAL_FAILURE(read_block(input, setup.mesh.gv_k[k], nb, block));
            }
        }

        const auto result = internal::project_bands(setup, state, spin);
        EXPECT_TRUE(result.scf_converged);
        EXPECT_NEAR(result.energy_ha, sample.energy, 1e-5);
        EXPECT_NEAR(result.e_entropy_ha, smeared ? -0.07462193 / 2 : 0, 1e-5);
        EXPECT_EQ(result.spins,
                  (spin ? std::vector<std::string>{"up", "down"} : std::vector<std::string>{"restricted"}));
        EXPECT_EQ(result.band_counts, std::vector<std::size_t>(ns, nb));
        ASSERT_EQ(result.k_weights, std::vector<double>(nk, smeared ? 0.5 : 1.0));
        using Points = std::vector<std::array<double, 3>>;
        EXPECT_EQ(result.kfrac, (smeared ? Points{{-0.25, 0, 0}, {0.25, 0, 0}} : Points{{0, 0, 0}}));
        EXPECT_EQ(result.atom_indices, (std::vector<std::size_t>{0, 0, 0, 0, 1, 1, 1, 1}));
        const int z = spin ? 13 : 14;
        EXPECT_EQ(result.atomic_numbers, (std::vector<int>{14, 14, 14, 14, z, z, z, z}));
        EXPECT_EQ(result.radial_ordinals, (std::vector<int>{1, 2, 2, 2, 1, 2, 2, 2}));
        EXPECT_EQ(result.angular_momenta, (std::vector<int>{0, 1, 1, 1, 0, 1, 1, 1}));
        EXPECT_EQ(result.harmonics, (std::vector<std::string>{"s", "pz", "px", "py", "s", "pz", "px", "py"}));
        ASSERT_EQ(result.weights.shape(), (std::array<std::size_t, 4>{ns, nk, nb, 8}));
        ASSERT_EQ(result.eigenvalues_ha.shape(), (std::array<std::size_t, 3>{ns, nk, nb}));
        ASSERT_EQ(result.occupations.shape(), result.eigenvalues_ha.shape());
        ASSERT_EQ(result.populations.shape(), (std::array<std::size_t, 2>{ns, 2}));
        for (std::size_t s = 0; s < ns; ++s)
        {
            std::array<double, 2> totals{};
            for (std::size_t k = 0; k < nk; ++k)
            {
                SCOPED_TRACE(s * nk + k);
                const auto first = offset + (s * nk + k) * nb;
                check_block(result, s, k, diamond, std::span(pins).subspan(first, nb), totals);
            }
            for (std::size_t i = 0; i < 2; ++i)
            {
                EXPECT_NEAR(result.populations(s, i), sample.populations[2 * s + i], 1e-4);
                EXPECT_NEAR(result.populations(s, i), totals[i], 1e-12);
            }
        }
        offset += ns * nk * nb;
    }
    EXPECT_EQ(offset, pins.size());
}
} // namespace ATV::cpu::pw
