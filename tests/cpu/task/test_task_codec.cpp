/// @file tests/cpu/task/test_task_codec.cpp
/// @brief Unit tests of cpu/task/task_codec.h: `pack` / `unpack` of every
///        task kind field for field, rejection of tampered, truncated and
///        padded payloads, and the `TaskResult` codec.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "atomiverse/cpu/task/task_codec.h"
#include "atomiverse/cpu/task/task_spec.h"

using namespace ATV;
using namespace ATV::cpu::task;

namespace
{

// MD / Minimize: magic 4 + kind 1 + units style 1 + entry count 4.
constexpr std::size_t kTaskKindOffset = 4;
constexpr std::size_t kUnitsOffset = 5;
constexpr std::size_t kFirstComponentIdOffset = 10;
constexpr std::size_t kFirstPhaseOffset = 13;
// SinglePoint carries no entry-count word: its single component ID follows
// the task-kind byte directly (magic 4 + kind 1).
constexpr std::size_t kSinglePointComponentIdOffset = 6;

template <typename T>
void write_scalar(std::vector<std::byte>& bytes, std::size_t offset, T value)
{
    std::memcpy(bytes.data() + offset, &value, sizeof(T));
}

TaskSpec make_md_spec()
{
    std::vector<MDComponentEntry> entries;
    entries.push_back(MDComponentEntry{NeighborListParams{6.0, 0.3}, MDBinding{ATV::md::Phase::force, -10}});
    entries.push_back(MDComponentEntry{PairLJCutParams{0.0104, 3.4, 6.0}, MDBinding{ATV::md::Phase::force, 0}});
    entries.push_back(
        MDComponentEntry{BondHarmonicParams{{15.2, 2.5}, {1.53, 1.09}}, MDBinding{ATV::md::Phase::force, 1}});
    entries.push_back(MDComponentEntry{AngleHarmonicParams{{2.7}, {1.911}}, MDBinding{ATV::md::Phase::force, 2}});
    entries.push_back(MDComponentEntry{DihedralMultiHarmonicParams{{{1.73, -4.49, 0.776, 6.99, 0.0}}},
                                       MDBinding{ATV::md::Phase::pre_force, 3}});
    entries.push_back(MDComponentEntry{VelocityVerletParams{0.5}, std::nullopt});
    entries.push_back(MDComponentEntry{InitVelocityParams{300.0, 4242u}, std::nullopt});
    entries.push_back(MDComponentEntry{NoseHooverParams{300.0, 100.0, 0.5}, std::nullopt});
    entries.push_back(MDComponentEntry{FixLangevinParams{300.0, 250.0, 100.0, 0.5, 97u}, std::nullopt});
    entries.push_back(MDComponentEntry{FixCsvrParams{300.0, 50.0, 0.5, 13u}, std::nullopt});
    // A group thermostat with the COM bias: the type run and the bias byte
    // must survive the roundtrip.
    entries.push_back(MDComponentEntry{FixCsvrParams{420.0, 100.0, 1.0, 21u, {2, 7, 9}, 1}, std::nullopt});
    // Every NPT knob is spelled with a NON-default value so the roundtrip
    // cannot pass by accident on a codec that drops the tail fields.
    entries.push_back(MDComponentEntry{
        NoseHooverNhParams{300.0, 100.0, 6.2e-7, 1000.0, 0.5, 0.2, 4, 5, {true, false, true}, 350.0}, std::nullopt});
    entries.push_back(MDComponentEntry{ParrinelloRahmanNptParams{300.0, 1e-4, 100.0, 1000.0, 0.5}, std::nullopt});
    entries.push_back(MDComponentEntry{BerendsenBarostatParams{1e-4, 1000.0, 0.5, 2.0}, std::nullopt});
    // Electrostatics. All three ride the categorical (`std::nullopt`)
    // evaluator slot — it is plural, so cut-off Coulomb and the matched
    // Ewald real/reciprocal pair join the pair styles rather than replace
    // them. α is spelled identically on `CoulLongParams` and
    // `KSpacePmeParams`: an unmatched α is a driver-level build error, so
    // the wire mirror has to carry the number twice, exactly.
    entries.push_back(MDComponentEntry{PairCoulCutParams{6.0, 0.0, 0.0, 0.8333333333333334, 14.39914}, std::nullopt});
    entries.push_back(MDComponentEntry{PairCoulCutParams{6.0}, std::nullopt});
    entries.push_back(MDComponentEntry{NeighborListParams{6.0, std::nullopt}, std::nullopt});
    entries.push_back(
        MDComponentEntry{PairLJCutParams{0.0104, 3.4, 6.0, 0.5, 1, 1, {}, {}, true, false}, std::nullopt});
    // The per-type LJ table form, special weights and shift flag.
    entries.push_back(MDComponentEntry{PairLJCutParams{0.0,
                                                       0.0,
                                                       6.0,
                                                       0.0,
                                                       0.0,
                                                       0.5,
                                                       {{0, 0, 0.0104, 3.4}, {0, 1, 0.005, 3.0}, {1, 1, 0.002, 2.6}},
                                                       {},
                                                       false,
                                                       false},
                                       std::nullopt});
    entries.push_back(MDComponentEntry{CoulLongParams{0.5833333333333334, 6.0, 0.0, 0.25, 0.75}, std::nullopt});
    entries.push_back(MDComponentEntry{KSpacePmeParams{0.5833333333333334, 0.5, 6}, std::nullopt});
    entries.push_back(MDComponentEntry{ThermoParams{100}, MDBinding{ATV::md::Phase::end_of_step, 50}});
    // The first payload carrying a VARIABLE-LENGTH field (the filename): a
    // codec that writes a fixed-size struct blob, or that forgets the length
    // prefix, cannot survive the field-exact roundtrip below. Rides the
    // categorical (`std::nullopt`) recorder slot, as `set_record` does.
    entries.push_back(MDComponentEntry{XyzRecorderParams{"traj.xyz", 100}, std::nullopt});
    // AM1 is MD-legal as well as SinglePoint-legal (py-am1-forces): the
    // evaluator slot is plural, so a semiempirical force source rides the
    // categorical (`std::nullopt`) evaluator slot exactly like the pair
    // styles above and gives BOMD from a launcher payload. The byte layout
    // is the one `SinglePointTask` already writes (i32 charge, i32
    // multiplicity, i32 max_iter, f64 density_tol, f64 energy_tol).
    entries.push_back(MDComponentEntry{AM1Params{-1, 2, 50, 1e-6, 1e-8}, std::nullopt});
    // Plane-wave DFT as an MD force source : like AM1 above it
    // rides the categorical (`std::nullopt`) evaluator slot, giving
    // plane-wave BOMD from a launcher payload. Wire ID 20.
    //
    // Every one of the fifteen fields has a NON-DEFAULT value: a codec that
    // drops a tail field would otherwise decode back into the `cpu::pw::PW`
    // default and the roundtrip would pass on a hole. Two cases to watch:
    //   * `xc = 0` is LSDA. `XCType::PBE == 1` is the default, so a `1`
    //     here would be exactly the silent-drop hole this entry closes.
    //   * `smearing = 2` is Methfessel-Paxton (`Smearing::none == 0` is the
    //     default), and `mp_order = 2` is the order that only that arm
    //     reads — both enums cross the wire as i32.
    entries.push_back(MDComponentEntry{
        PWParams{/*potentials=*/{{14, PWPotentialFormat::gth, "GTH-PBE-q4"}, {8, PWPotentialFormat::upf, "O.upf"}},
                 /*ecut_ry=*/4.0,
                 /*k_points=*/{{2, 3, 4}, true, false},
                 /*tol=*/1e-4,
                 /*max_iter=*/3,
                 /*mix_beta=*/0.5,
                 /*pulay_depth=*/3,
                 /*xc=*/0,
                 /*spin_polarized=*/true,
                 /*multiplicity=*/2,
                 /*smearing=*/2,
                 /*degauss=*/0.05,
                 /*mp_order=*/2,
                 /*extra_bands=*/6},
        std::nullopt});
    // ── The widened real-space catalogue (py-pair-styles) ────────────────
    //
    // Nine appended IDs (27-35) with fresh payloads. All nine ride the categorical
    // (`std::nullopt`) evaluator slot — the slot is plural, so a pair style
    // JOINS `PairLJCut` above rather than replacing it, and the three bonded
    // styles join it the way `BondHarmonic` already does.
    //
    // The house rule applies throughout: EVERY field of every mirror is
    // spelled with a non-default, mutually distinct value. Six of the nine
    // are "some doubles then a cutoff" and would decode into each other's
    // shapes unnoticed otherwise.

    // `PairMorseParams` — D [eV], α [Å⁻¹], r₀ [Å], cutoff [Å]. Four doubles,
    // the same arity as `PairBuckParams` below, so the two are told apart
    // only by their IDs; the values differ by orders of magnitude here so a
    // swapped arm is a visible diff and not a plausible one.
    entries.push_back(
        MDComponentEntry{PairMorseParams{/*D=*/0.35, /*alpha=*/1.4, /*r0=*/2.9, /*cutoff=*/7.0}, std::nullopt});
    // `PairBuckParams` — A [eV], ρ [Å], C [eV·Å⁶], cutoff [Å].
    entries.push_back(MDComponentEntry{PairBuckParams{/*A=*/1500.0,
                                                      /*rho=*/0.29,
                                                      /*C=*/25.0,
                                                      /*cutoff=*/8.0},
                                       std::nullopt});
    // `PairBornParams` — the MULTI-TYPE Fumi-Tosi table, mirrored as PARALLEL
    // VECTORS (the `BondHarmonicParams` shape) rather than as a vector of
    // `BornTypeCoeff`: the codec's variable-length primitive is a
    // length-prefixed run of one scalar type, so a vector-of-struct has no
    // layout. The single-type C++ constructor stays expressible as one-row
    // vectors — that is what the materializer parity test uses.
    //
    // TWO rows, keyed by force-field types used as-is in `kAtom_type`
    // (11 and 17, deliberately not 0/1): a Na-Cl row and a Cl-Cl row. `type_i` and `type_j` therefore differ from
    // each other AND row to row, so a codec that swapped the two integer
    // vectors, or wrote one row twice, cannot survive the roundtrip. Five
    // vectors, or wrote one row twice, cannot survive the roundtrip. Both flags
    // carry their NON-default values, so a
    // codec that dropped either byte decodes the defaults and fails.
    entries.push_back(MDComponentEntry{PairBornParams{/*type_i=*/{11, 17},
                                                      /*type_j=*/{17, 17},
                                                      /*A=*/{0.2637, 1.6},
                                                      /*rho=*/{0.317, 0.338},
                                                      /*sigma=*/{2.755, 3.170},
                                                      /*C=*/{1.05, 72.4},
                                                      /*D=*/{0.499, 145.4},
                                                      /*cutoff=*/9.0,
                                                      /*energy_shift=*/false,
                                                      /*tail=*/true},
                                       std::nullopt});
    // `PairYukawaParams` — A [eV·Å], κ [Å⁻¹], cutoff [Å].
    entries.push_back(MDComponentEntry{PairYukawaParams{/*A=*/2.5, /*kappa=*/0.8, /*cutoff=*/7.5}, std::nullopt});
    // `PairWcaParams` — ε [eV], σ [Å] and NOTHING ELSE: WCA's cutoff is
    // derived (2^(1/6)·σ), not chosen, so the mirror is the only two-double
    // pair payload on the wire. A codec that appended a cutoff "for
    // symmetry" would be caught by `require_end()`, not by these values.
    entries.push_back(MDComponentEntry{PairWcaParams{/*epsilon=*/0.0125, /*sigma=*/3.15}, std::nullopt});
    // `PairDpdParams` — a [eV/Å], γ, T [K], cutoff [Å], dt [fs], seed.
    // The seed is a **u64** (`cpu::PairDpd`'s own type), where `FixLangevin`
    // and `FixCSVR` carry u32 ones: 99 is deliberately small so a codec that
    // wrote it through the existing `u32` helper would still roundtrip the
    // VALUE — the width is pinned by the layout, and the field-exact
    // roundtrip plus `require_end()` is what catches four missing bytes.
    entries.push_back(MDComponentEntry{PairDpdParams{/*a=*/25.0,
                                                     /*gamma=*/4.5,
                                                     /*temperature=*/300.0,
                                                     /*cutoff=*/2.5,
                                                     /*dt=*/0.5,
                                                     /*seed=*/99u},
                                       std::nullopt});
    // `BondFeneParams` — per-bond-type K [eV/Å²] and R₀ [Å]. Same two-vector
    // shape as `BondHarmonicParams`, hence its own ID and two rows here: a
    // swapped arm would decode a maximum extension as an equilibrium length.
    entries.push_back(MDComponentEntry{BondFeneParams{/*K=*/{30.0, 21.5}, /*R0=*/{1.5, 2.0}}, std::nullopt});
    // `DihedralCharmmParams` — K [eV], multiplicity n (≥ 1), δ [rad]. The
    // FIRST payload on the wire carrying a variable-length INTEGER vector;
    // the existing `vec` helper is f64-only, so `n` needs its own
    // length-prefixed run. Two types with DIFFERENT multiplicities, because
    // an implementation that pushed `n` through the double vector would
    // roundtrip {1, 3} unharmed as doubles and only differ in bytes.
    entries.push_back(MDComponentEntry{DihedralCharmmParams{/*K=*/{0.25, 0.6},
                                                            /*n=*/{1, 3},
                                                            /*delta=*/{std::numbers::pi, 0.7853981633974483},
                                                            {0.25, 0.75},
                                                            {{1, 2, 0.3, 1.2}}},
                                       std::nullopt});
    entries.push_back(MDComponentEntry{DihedralCharmmParams{{0.25}, {3}, {0.5}}, std::nullopt});
    // `ImproperHarmonicParams` — K [eV/rad²], χ₀ [rad]. Two-vector shape
    // again, so distinct values in both rows and both vectors.
    entries.push_back(MDComponentEntry{ImproperHarmonicParams{/*K=*/{0.4, 0.9},
                                                              /*chi0=*/{1.5707963267948966, 0.2}},
                                       std::nullopt});
    // The per-type `PairLJCut` mirror (rows with and without a per-pair
    // cutoff, plus r^-4 rows) and the fused `PairLJCutCoulLong` (ID 36) with
    // every field off its default.
    PairLJCutParams typed{0.0, 0.0, 9.5, 0.0, 0.5, 0.75};
    typed.coeffs = {{1, 1, 0.011, 3.1, 7.25}, {2, 2, 0.042, 4.2}};
    typed.r4 = {{1, 2, 0.061, 2.4, 6.5}};
    typed.tail = true;
    typed.mix = LJCutMix::geometric;
    entries.push_back(MDComponentEntry{typed, std::nullopt});
    PairLJCutCoulLongParams fused{{{0, 0, 0.013, 3.3, 8.5}, {0, 1, 0.02, 3.6}},
                                  0.31,
                                  9.25,
                                  0.1,
                                  0.2,
                                  0.3,
                                  0.4,
                                  0.6,
                                  0.7,
                                  false,
                                  {{0, 1, 0.07, 2.6, 5.5}},
                                  /*tail=*/true,
                                  /*switch_inner=*/7.5,
                                  /*potential_switch=*/6.5,
                                  LJCutMix::sixthpower};
    entries.push_back(MDComponentEntry{fused, std::nullopt});
    // `AngleCosineParams` — one K [eV] run, two distinct types; and
    // `FixEfieldParams` — three distinct field components [V/Å], bound
    // explicitly so its phase/order also roundtrips.
    entries.push_back(MDComponentEntry{AngleCosineParams{/*K=*/{0.0258, 1.5}}, std::nullopt});
    entries.push_back(MDComponentEntry{FixEfieldParams{/*Ex=*/0.01, /*Ey=*/-0.02, /*Ez=*/0.3},
                                       MDBinding{ATV::md::Phase::post_force, 100}});
    // `MrecRecorderParams` — every field off its default so a swapped or
    // dropped field cannot roundtrip by accident.
    entries.push_back(MDComponentEntry{MrecRecorderParams{"run/traj.mrec", /*every=*/25, /*flush_every=*/9,
                                                          /*durable=*/false},
                                       std::nullopt});
    entries.push_back(MDComponentEntry{BrownianParams{0.01, 0.125, 1.25, 0x123456789abcdef0ULL},
                                       MDBinding{ATV::md::Phase::initial_integrate, -7}});
    entries.push_back(MDComponentEntry{ZeroMomentumParams{71}, std::nullopt});
    entries.push_back(MDComponentEntry{KSpacePppmParams{0.27, 1.1, 5, {24, 32, 40}}, std::nullopt});
    entries.push_back(MDComponentEntry{KSpacePppmParams{0.27, 1.1, 5, {24, 32, 40}, 0.125}, std::nullopt});
    entries.push_back(MDComponentEntry{KSpacePppmParams{0.27, 1.1, 5, {}, 0.0}, std::nullopt});
    // The driver's capture budget exceeds 2^32 so a narrowed wire field
    // cannot roundtrip either.
    return TaskSpec(MDTask{std::move(entries), 7,
                           /*capture_buffer_bytes=*/5'000'000'017ULL});
}

TaskSpec make_minimize_spec()
{
    std::vector<MinimizeComponentEntry> entries;
    entries.push_back(
        MinimizeComponentEntry{NeighborListParams{6.0, 0.3}, MinimizeBinding{ATV::minimizer::Phase::force, -10}});
    entries.push_back(
        MinimizeComponentEntry{PairLJCutParams{0.0104, 3.4, 6.0}, MinimizeBinding{ATV::minimizer::Phase::force, 0}});
    entries.push_back(MinimizeComponentEntry{LBFGSParams{7, 0.02, 12}, std::nullopt});
    // One spec carries every optimizer mirror. A Minimize driver accepts
    // exactly one Optimizer — but the codec layer is validation-free: an
    // entry list is a list, and singularity is the driver's rule, enforced
    // at `Minimize::build()` (`validate_components`), not on the wire. So
    // one spec is the cheapest way to make the roundtrip cover every
    // payload AND their relative order in the byte stream.
    //
    // Every field of every mirror is spelled with a NON-DEFAULT value: a codec
    // that drops a tail field
    // would otherwise decode back into the C++ default and the field-exact
    // roundtrip would pass on a hole.
    entries.push_back(MinimizeComponentEntry{CGParams{/*alpha0=*/0.03}, std::nullopt});
    entries.push_back(MinimizeComponentEntry{FIREParams{/*dt0=*/0.2,
                                                        /*dt_max=*/2.5,
                                                        /*n_min=*/3,
                                                        /*f_inc=*/1.2,
                                                        /*f_dec=*/0.4,
                                                        /*alpha0=*/0.15,
                                                        /*f_alpha=*/0.98,
                                                        /*max_step=*/0.3},
                                             std::nullopt});
    entries.push_back(MinimizeComponentEntry{IsotropicCellRelaxParams{/*P_target=*/1e-4,
                                                                      /*alpha0=*/0.08,
                                                                      /*max_scale=*/0.07,
                                                                      /*bulk_mod=*/0.5},
                                             std::nullopt});
    // The per-axis mask is the only bool triple on the Minimize wire, so it
    // gets an ASYMMETRIC pattern: {false, false, true} survives neither a
    // codec that writes one bool for all three nor one that swaps two of
    // them. Not all-false: that would be a cell relax that relaxes nothing.
    entries.push_back(MinimizeComponentEntry{
        AnisotropicCellRelaxParams{UniformStress{2e-4, {false, false, true}}, 0.09, 0.06, 0.75}, std::nullopt});
    entries.push_back(MinimizeComponentEntry{TriclinicCellRelaxParams{/*alpha0=*/0.03,
                                                                      /*max_strain=*/0.04,
                                                                      /*bulk_mod=*/0.6},
                                             std::nullopt});
    entries.push_back(MinimizeComponentEntry{JointIsotropicRelaxParams{/*P_target=*/3e-4,
                                                                       /*atom_step=*/0.02,
                                                                       /*alpha0=*/0.07,
                                                                       /*max_scale=*/0.04,
                                                                       /*bulk_mod=*/0.8},
                                             std::nullopt});
    return TaskSpec(MinimizeTask{std::move(entries), 55, ForceConvergedParams{0.02, 0.01, 0.003, 0.002, 2e-6}});
}

void expect_runtime_error(const std::vector<std::byte>& bytes, const std::string& needle)
{
    try
    {
        (void)unpack(bytes.data(), bytes.size());
        FAIL() << "tampered payload was accepted";
    }
    catch (const std::runtime_error& err)
    {
        EXPECT_NE(std::string(err.what()).find(needle), std::string::npos) << err.what();
    }
}

} // namespace

// ── pack / unpack: field-exact roundtrips ───────────────────────────────

TEST(TaskCodec, UnpackInvertsPackForMdTask)
{
    const TaskSpec spec = make_md_spec();
    const auto bytes = pack(spec);
    const TaskSpec back = unpack(bytes.data(), bytes.size());
    ASSERT_EQ(back.kind(), TaskKind::MD);
    EXPECT_TRUE(back.md() == spec.md());
}

TEST(TaskCodec, UnpackInvertsPackForSinglePointTask)
{
    AM1Params p{-1, 2, 50, 1e-6, 1e-8};
    const TaskSpec spec(SinglePointTask{p});
    const auto bytes = pack(spec);
    const TaskSpec back = unpack(bytes.data(), bytes.size());
    ASSERT_EQ(back.kind(), TaskKind::SinglePoint);
    EXPECT_EQ(back.single_point().evaluator, p);
}

TEST(TaskCodec, UnpackInvertsPackForMinimizeTaskWithTypedPhase)
{
    const TaskSpec spec = make_minimize_spec();
    const auto bytes = pack(spec);
    const TaskSpec back = unpack(bytes.data(), bytes.size());
    ASSERT_EQ(back.kind(), TaskKind::Minimize);
    EXPECT_TRUE(back.minimize() == spec.minimize());
    const auto& binding = back.minimize().entries[0].binding;
    ASSERT_TRUE(binding);
    EXPECT_EQ(binding->phase, ATV::minimizer::Phase::force);
}

// The criterion is the LAST thing the Minimize packer writes (entries, then
// `max_iter`, then the convergence criterion), so every alternative has to
// survive as the byte-stream tail: a decoder that reads a fixed five doubles
// there, or that forgets to dispatch on the criterion id, ends up either
// short or with trailing bytes — and `require_end()` is the only thing
// standing between that and a silently wrong tolerance.
TEST(TaskCodec, UnpackInvertsPackForEveryMinimizeCriterion)
{
    // Pressure/Stress spelled with NON-DEFAULT values throughout. The target
    // is deliberately positive on both: only the TOLERANCE is required to be
    // positive (`PressureConverged` / `StressConverged` throw on ptol/stol
    // <= 0 and on nothing else), and the mask triple is asymmetric so a
    // codec writing one bool for three cannot pass.
    const std::vector<MinimizeCriterionParams> criteria{
        ForceConvergedParams{0.02, 0.01, 0.003, 0.002, 2e-6}, PressureConvergedParams{/*P_target=*/1e-4, /*ptol=*/5e-4},
        StressConvergedParams{UniformStress{1.5e-3, {true, false, true}}, 2e-3},
        StressConvergedParams{std::monostate{}, 2e-3},
        StressConvergedParams{ATV::cpu::StressTarget::Components{0, -1, std::nullopt, 2, std::nullopt, -3}, 1e-5}};

    for (std::size_t i = 0; i < criteria.size(); ++i)
    {
        SCOPED_TRACE("criterion alternative " + std::to_string(i));
        std::vector<MinimizeComponentEntry> entries;
        entries.push_back(
            MinimizeComponentEntry{NeighborListParams{6.0, 0.3}, MinimizeBinding{ATV::minimizer::Phase::force, -10}});
        entries.push_back(MinimizeComponentEntry{PairLJCutParams{0.0104, 3.4, 6.0},
                                                 MinimizeBinding{ATV::minimizer::Phase::force, 0}});
        // A cell relaxer, because the pressure/stress criteria are what a
        // variable-cell run terminates on — this is the pairing the wire
        // has to carry, not an arbitrary optimizer.
        entries.push_back(MinimizeComponentEntry{IsotropicCellRelaxParams{0.0, 0.08, 0.08, 0.5}, std::nullopt});
        const TaskSpec spec(MinimizeTask{std::move(entries), 33, criteria[i]});

        const auto bytes = pack(spec);
        const TaskSpec back = unpack(bytes.data(), bytes.size());
        ASSERT_EQ(back.kind(), TaskKind::Minimize);
        // The alternative itself, not just the numbers: `PressureConverged`
        // and the first two `ForceConverged` tolerances are both "two
        // doubles", so an id written but ignored would roundtrip a
        // pressure test back as a force test with plausible values.
        EXPECT_EQ(back.minimize().convergence.index(), criteria[i].index());
        EXPECT_TRUE(back.minimize() == spec.minimize());
    }
}

TEST(TaskCodec, UnpackInvertsPackForEveryUnitsStyle)
{
    for (const auto style : {units::Style::lj, units::Style::real, units::Style::metal, units::Style::nano})
    {
        SinglePointTask single{AM1Params{}};
        single.units = style;
        const auto single_bytes = pack(TaskSpec(single));
        EXPECT_EQ(unpack(single_bytes.data(), single_bytes.size()).single_point().units, style);
        MDTask md{{}, 3};
        md.units = style;
        const auto md_bytes = pack(TaskSpec(md));
        EXPECT_EQ(static_cast<units::Style>(md_bytes[kUnitsOffset]), style);
        EXPECT_EQ(unpack(md_bytes.data(), md_bytes.size()).md().units, style);
        MinimizeTask min{{}, 3, {}};
        min.units = style;
        const auto min_bytes = pack(TaskSpec(min));
        EXPECT_EQ(unpack(min_bytes.data(), min_bytes.size()).minimize().units, style);
    }
}

TEST(TaskCodec, UnpackInvertsPackForEmptyEntryLists)
{
    const TaskSpec md(MDTask{{}, 3});
    const auto md_bytes = pack(md);
    EXPECT_TRUE(unpack(md_bytes.data(), md_bytes.size()).md().entries.empty());

    const TaskSpec min(MinimizeTask{{}, 3, {}});
    const auto min_bytes = pack(min);
    EXPECT_TRUE(unpack(min_bytes.data(), min_bytes.size()).minimize().entries.empty());
}

TEST(TaskCodec, UnpackInvertsPackForZeroAndWideBudgets)
{
    for (std::int64_t budget : {std::int64_t{0}, std::int64_t{1} << 40})
    {
        const TaskSpec md(MDTask{{}, budget});
        const TaskSpec min(MinimizeTask{{}, budget, {}});
        const auto md_bytes = pack(md);
        const auto min_bytes = pack(min);
        EXPECT_EQ(unpack(md_bytes.data(), md_bytes.size()).md().n_steps, budget);
        EXPECT_EQ(unpack(min_bytes.data(), min_bytes.size()).minimize().max_iter, budget);
    }
}

TEST(TaskCodec, UnpackInvertsPackForDistanceConstraintRules)
{
    FixShakeParams shake{0.5, 1e-7, 371};
    shake.constrain_bond(2, 1.09);
    shake.constrain_angle(4, 1.72);
    FixRattleParams rattle{0.25, 1e-8, 913};
    rattle.constrain_bond(7, 1.1);
    rattle.constrain_angle(9, 1.6);
    FixLincsParams lincs{0.125, 1e-9, 77, 6};
    lincs.constrain_bond(3, 1.01);
    lincs.constrain_angle(5, 1.63);
    const TaskSpec spec(MDTask{{{shake, std::nullopt}, {rattle, std::nullopt}, {lincs, std::nullopt}}, 12});
    const auto bytes = pack(spec);
    const auto copy = unpack(bytes.data(), bytes.size());
    ASSERT_EQ(copy.md().entries.size(), 3u);
    EXPECT_EQ(std::get<FixShakeParams>(copy.md().entries[0].params), shake);
    EXPECT_EQ(std::get<FixRattleParams>(copy.md().entries[1].params), rattle);
    EXPECT_EQ(std::get<FixLincsParams>(copy.md().entries[2].params), lincs);
    EXPECT_EQ(std::get<FixLincsParams>(copy.md().entries[2].params).order, 6);
    // The LINCS order is the last field on the wire: one byte short fails.
    EXPECT_THROW((void)unpack(bytes.data(), bytes.size() - 1), std::runtime_error);
}

// ── unpack: tampered payloads ───────────────────────────────────────────

TEST(TaskCodec, UnpackRejectsUnknownUnitsStyle)
{
    auto bytes = pack(make_md_spec());
    bytes[kUnitsOffset] = std::byte{8};
    expect_runtime_error(bytes, "unknown units style 8");
}

TEST(TaskCodec, UnpackRejectsUnknownTaskKindAndComponentId)
{
    auto bytes = pack(make_md_spec());
    bytes[kTaskKindOffset] = std::byte{9};
    expect_runtime_error(bytes, "task_kind 9");
    bytes = pack(make_md_spec());
    write_scalar<std::uint16_t>(bytes, kFirstComponentIdOffset, 999);
    expect_runtime_error(bytes, "component_id 999");
}

TEST(TaskCodec, UnpackRejectsComponentOfAnotherTaskKindNamingBoth)
{
    auto md_bytes = pack(make_md_spec());
    write_scalar<std::uint16_t>(md_bytes, kFirstComponentIdOffset, static_cast<std::uint16_t>(ComponentId::LBFGS));
    expect_runtime_error(md_bytes, "belongs to Minimize, not MD");

    // Same rule for the six optimizers added with the full minimize domain:
    // CG is Minimize-only, so an MD payload naming it is refused by NAME,
    // not by a bare "unknown component". One representative is enough — the
    // six share the `read_md_params` default arm — and both standalone Coulomb
    // entries on the MD side carry five doubles.
    md_bytes = pack(make_md_spec());
    write_scalar<std::uint16_t>(md_bytes, kFirstComponentIdOffset, static_cast<std::uint16_t>(ComponentId::CG));
    expect_runtime_error(md_bytes, "belongs to Minimize, not MD");

    auto min_bytes = pack(make_minimize_spec());
    write_scalar<std::uint16_t>(min_bytes, kFirstComponentIdOffset,
                                static_cast<std::uint16_t>(ComponentId::VelocityVerlet));
    expect_runtime_error(min_bytes, "belongs to MD, not Minimize");

    // AM1 has TWO legal homes (MD and SinglePoint) and one illegal one, so
    // its diagnostic names both — the dual "MD/Minimize" shape PairLJCut and
    // NeighborList already use.
    auto min_am1_bytes = pack(make_minimize_spec());
    write_scalar<std::uint16_t>(min_am1_bytes, kFirstComponentIdOffset, static_cast<std::uint16_t>(ComponentId::AM1));
    expect_runtime_error(min_am1_bytes, "belongs to MD/SinglePoint, not Minimize");

    // The reverse direction of the same rule: SinglePoint carries exactly one
    // component and it is AM1. Any other ID there is still refused, naming
    // where that component does belong.
    auto sp_bytes = pack(TaskSpec(SinglePointTask{AM1Params{}}));
    write_scalar<std::uint16_t>(sp_bytes, kSinglePointComponentIdOffset,
                                static_cast<std::uint16_t>(ComponentId::VelocityVerlet));
    expect_runtime_error(sp_bytes, "belongs to MD, not SinglePoint");
}

TEST(TaskCodec, UnpackRejectsPhaseSlotOutsideItsOwnDomain)
{
    auto bytes = pack(make_minimize_spec());
    write_scalar<std::uint32_t>(bytes, kFirstPhaseOffset,
                                static_cast<std::uint32_t>(ATV::slot_count<ATV::minimizer::Phase>()));
    expect_runtime_error(bytes, "minimizer::Phase");
}

TEST(TaskCodec, PackRejectsMixingWithoutTypedRows)
{
    PairLJCutParams scalar{1, 1, 2.5};
    scalar.mix = LJCutMix::geometric;
    const TaskSpec spec(MDTask{{MDComponentEntry{scalar, std::nullopt}}, 1});
    EXPECT_THROW(pack(spec), std::invalid_argument);
}

TEST(TaskCodec, UnpackRejectsInvalidMixingByte)
{
    PairLJCutParams typed;
    typed.cutoff = 2.5;
    typed.coeffs = {{0, 0, 1, 1}};
    const PairLJCutCoulLongParams fused{typed.coeffs, 0.5, 2.5};
    for (const auto& entry : {MDComponentEntry{typed, std::nullopt}, MDComponentEntry{fused, std::nullopt}})
    {
        auto bytes = pack(TaskSpec(MDTask{{entry}, 1}));
        // Rule is the last entry byte, followed by steps and capture capacity.
        bytes.at(bytes.size() - 2 * sizeof(std::uint64_t) - 1) = std::byte{255};
        expect_runtime_error(bytes, "LJ mixing rule");
    }
}

TEST(TaskCodec, UnpackRejectsTruncationAndTrailingBytes)
{
    const auto full = pack(make_minimize_spec());
    EXPECT_THROW((void)unpack(full.data(), full.size() / 2), std::runtime_error);
    auto trailing = full;
    trailing.push_back(std::byte{0});
    EXPECT_THROW((void)unpack(trailing.data(), trailing.size()), std::runtime_error);
}

// ── pack_result / unpack_result ─────────────────────────────────────────

TEST(TaskCodec, UnpackResultInvertsPackResult)
{
    const TaskResult result{17, true, "force_converged"};
    const auto bytes = pack_result(result);
    EXPECT_EQ(unpack_result(bytes.data(), bytes.size()), result);
}

TEST(TaskCodec, UnpackResultRejectsTruncation)
{
    const TaskResult result{17, true, "force_converged"};
    const auto bytes = pack_result(result);
    EXPECT_THROW((void)unpack_result(bytes.data(), bytes.size() - 1), std::runtime_error);
}

TEST(TaskCodec, UnpackPreservesExplicitPwOffsets)
{
    const PWParams params{.potentials = {{14, PWPotentialFormat::gth, "GTH-PBE-q4"}},
                          .k_points = {{2, 2, 3}, false, true, std::array{1, 0, 1}}};
    const TaskSpec spec(MDTask{{MDComponentEntry{params, std::nullopt}}, 1});
    const auto bytes = pack(spec);
    EXPECT_EQ(unpack(bytes.data(), bytes.size()).md(), spec.md());
}

TEST(TaskCodec, UnpackRestoresIndependentPressuresAndInactiveComponents)
{
    const cpu::StressTarget::Components target{1., std::nullopt, 0., -3., 4., std::nullopt};
    const cpu::StressTarget::Diagonal diagonal{0., std::nullopt, -3.};
    const std::vector<MinimizeComponentEntry> entries{
        {AnisotropicCellRelaxParams{diagonal, 0.07, 0.06, 1.}, std::nullopt},
        {TriclinicCellRelaxParams{0.05, 0.04, 2., target}, std::nullopt}};
    const TaskSpec spec(MinimizeTask{entries, 8, StressConvergedParams{target, 0.01}});
    const auto bytes = pack(spec);
    EXPECT_EQ(unpack(bytes.data(), bytes.size()).minimize(), spec.minimize());
}

TEST(TaskCodec, PackRejectsStaggeredPppmWithoutChangingOrdinaryWire)
{
    const KSpacePppmParams mesh{0.32, 2.0, 5, {16, 18, 20}, std::nullopt, true};
    EXPECT_NE(mesh, (KSpacePppmParams{0.32, 2.0, 5, {16, 18, 20}}));
    const TaskSpec spec(MDTask{{MDComponentEntry{mesh, std::nullopt}}, 1});
    EXPECT_THROW(pack(spec), std::invalid_argument);
}
