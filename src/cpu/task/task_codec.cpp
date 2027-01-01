/// @file cpu/task/task_codec.cpp
/// @brief TaskSpec typed-sum codec; no compatibility decoder.

#include "atomiverse/cpu/task/task_codec.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace ATV::cpu::task
{
namespace
{

constexpr char kTaskMagic[4] = {'A', 'T', 'V', 'T'};
constexpr char kResultMagic[4] = {'A', 'T', 'V', 'R'};

struct Writer
{
    std::vector<std::byte>& out;

    template <typename T>
    void raw(const T& value)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        const std::size_t at = out.size();
        out.resize(at + sizeof(T));
        std::memcpy(out.data() + at, &value, sizeof(T));
    }
    void u8(std::uint8_t v) { raw(v); }
    void u16(std::uint16_t v) { raw(v); }
    void u32(std::uint32_t v) { raw(v); }
    void i32(std::int32_t v) { raw(v); }
    void u64(std::uint64_t v) { raw(v); }
    void i64(std::int64_t v) { raw(v); }
    void f64(double v) { raw(v); }
    /// A flag, then the value when there is one.
    void opt(const std::optional<double>& v)
    {
        u8(v ? 1 : 0);
        if (v)
            f64(*v);
    }
    void vec(const std::vector<double>& values)
    {
        u64(values.size());
        for (double value : values)
            f64(value);
    }
    /// @brief Length-prefixed run of `i32`s — `vec`'s integer twin.
    ///
    /// `vec` is f64-only, and a per-type INTEGER (`DihedralCharmmParams::n`,
    /// `PairBornParams::type_i` / `type_j`) is not a small double: the
    /// multiplicity is an `int` in the C++ constructor and the type keys index
    /// a table, so widening them through the double run would change both the
    /// layout and the type while roundtripping the values unharmed.
    ///
    /// @param values Integer run to write; the `u64` count precedes it.
    void vec_i32(const std::vector<int>& values)
    {
        u64(values.size());
        for (int value : values)
            i32(value);
    }
    /// @brief Length-prefixed LJ rows: per row i32 type_i, i32 type_j,
    ///        f64 epsilon, f64 sigma, u8 has_cutoff, f64 cutoff (0 if unset).
    void lj_rows(const std::vector<LJTypeCoeff>& rows)
    {
        u64(rows.size());
        for (const LJTypeCoeff& c : rows)
        {
            i32(c.type_i);
            i32(c.type_j);
            f64(c.epsilon);
            f64(c.sigma);
            u8(c.cutoff ? 1 : 0);
            f64(c.cutoff.value_or(0.0));
        }
    }
    /// @brief Length-prefixed r⁻⁴ rows: per row i32, i32, f64 S, f64 sigma,
    ///        f64 cutoff.
    void r4_rows(const std::vector<R4TypeCoeff>& rows)
    {
        u64(rows.size());
        for (const R4TypeCoeff& c : rows)
        {
            i32(c.type_i);
            i32(c.type_j);
            f64(c.strength);
            f64(c.sigma);
            f64(c.cutoff);
        }
    }
    void string(const std::string& value)
    {
        u64(value.size());
        const std::size_t at = out.size();
        out.resize(at + value.size());
        std::memcpy(out.data() + at, value.data(), value.size());
    }
};

struct Reader
{
    const std::byte* data;
    std::size_t size;
    std::size_t at = 0;

    template <typename T>
    T raw()
    {
        static_assert(std::is_trivially_copyable_v<T>);
        if (sizeof(T) > size - at)
            throw std::runtime_error("task_codec: truncated buffer at byte " + std::to_string(at));
        T value;
        std::memcpy(&value, data + at, sizeof(T));
        at += sizeof(T);
        return value;
    }
    std::uint8_t u8() { return raw<std::uint8_t>(); }
    std::uint16_t u16() { return raw<std::uint16_t>(); }
    std::uint32_t u32() { return raw<std::uint32_t>(); }
    std::int32_t i32() { return raw<std::int32_t>(); }
    std::uint64_t u64() { return raw<std::uint64_t>(); }
    std::int64_t i64() { return raw<std::int64_t>(); }
    double f64() { return raw<double>(); }
    std::optional<double> opt()
    {
        if (u8() == 0)
            return std::nullopt;
        return f64();
    }
    std::vector<double> vec()
    {
        const std::uint64_t n = u64();
        if (n > (size - at) / sizeof(double))
            throw std::runtime_error("task_codec: truncated vector payload");
        std::vector<double> values;
        values.reserve(static_cast<std::size_t>(n));
        for (std::uint64_t i = 0; i < n; ++i)
            values.push_back(f64());
        return values;
    }
    /// @brief Read a length-prefixed `i32` run written by `Writer::vec_i32`.
    ///
    /// The count is bounds-checked against the remaining bytes before any
    /// allocation, exactly as `vec` does: a corrupted length must fail as a
    /// truncation error, not as a multi-gigabyte reserve.
    ///
    /// @return The decoded integer run.
    /// @throws std::runtime_error When the declared count cannot fit.
    std::vector<int> vec_i32()
    {
        const std::uint64_t n = u64();
        if (n > (size - at) / sizeof(std::int32_t))
            throw std::runtime_error("task_codec: truncated vector payload");
        std::vector<int> values;
        values.reserve(static_cast<std::size_t>(n));
        for (std::uint64_t i = 0; i < n; ++i)
            values.push_back(i32());
        return values;
    }
    /// @brief Read rows written by `Writer::lj_rows`; the count is checked
    ///        against the remaining bytes before any allocation.
    std::vector<LJTypeCoeff> lj_rows()
    {
        constexpr std::size_t row_bytes = 4 + 4 + 8 + 8 + 1 + 8;
        const std::uint64_t n = u64();
        if (n > (size - at) / row_bytes)
            throw std::runtime_error("task_codec: truncated LJ row payload");
        std::vector<LJTypeCoeff> rows;
        rows.reserve(static_cast<std::size_t>(n));
        for (std::uint64_t k = 0; k < n; ++k)
        {
            LJTypeCoeff c{};
            c.type_i = i32();
            c.type_j = i32();
            c.epsilon = f64();
            c.sigma = f64();
            const std::uint8_t has = u8();
            const double cut = f64();
            if (has > 1)
                throw std::runtime_error("task_codec: bad LJ cutoff flag");
            if (has)
                c.cutoff = cut;
            rows.push_back(c);
        }
        return rows;
    }
    /// @brief Read rows written by `Writer::r4_rows`.
    std::vector<R4TypeCoeff> r4_rows()
    {
        constexpr std::size_t row_bytes = 4 + 4 + 8 + 8 + 8;
        const std::uint64_t n = u64();
        if (n > (size - at) / row_bytes)
            throw std::runtime_error("task_codec: truncated r^-4 row payload");
        std::vector<R4TypeCoeff> rows;
        rows.reserve(static_cast<std::size_t>(n));
        for (std::uint64_t k = 0; k < n; ++k)
        {
            R4TypeCoeff c{};
            c.type_i = i32();
            c.type_j = i32();
            c.strength = f64();
            c.sigma = f64();
            c.cutoff = f64();
            rows.push_back(c);
        }
        return rows;
    }
    std::string string()
    {
        const std::uint64_t n = u64();
        if (n > size - at)
            throw std::runtime_error("task_codec: truncated string payload");
        std::string value(reinterpret_cast<const char*>(data + at), static_cast<std::size_t>(n));
        at += static_cast<std::size_t>(n);
        return value;
    }
    void require_end() const
    {
        if (at != size)
            throw std::runtime_error("task_codec: trailing " + std::to_string(size - at) + " bytes after payload");
    }
};

void write_mix(Writer& w, LJCutMix mix)
{
    if (mix > LJCutMix::sixthpower)
        throw std::invalid_argument("task_codec: invalid LJ mixing rule");
    w.u8(static_cast<std::uint8_t>(mix));
}

LJCutMix read_mix(Reader& r)
{
    const auto mix = static_cast<LJCutMix>(r.u8());
    if (mix > LJCutMix::sixthpower)
        throw std::runtime_error("task_codec: invalid LJ mixing rule");
    return mix;
}

void write(Writer& w, const PairLJCutParams& p)
{
    (void)p.typed();
    w.f64(p.epsilon);
    w.f64(p.sigma);
    w.f64(p.cutoff);
    w.f64(p.s12);
    w.f64(p.s13);
    w.f64(p.s14);
    w.lj_rows(p.coeffs);
    w.r4_rows(p.r4);
    w.u8(p.tail ? 1 : 0);
    w.u8(p.energy_shift ? 1 : 0);
    write_mix(w, p.mix);
}

PairLJCutParams read_pair_lj(Reader& r)
{
    PairLJCutParams p;
    p.epsilon = r.f64();
    p.sigma = r.f64();
    p.cutoff = r.f64();
    p.s12 = r.f64();
    p.s13 = r.f64();
    p.s14 = r.f64();
    p.coeffs = r.lj_rows();
    p.r4 = r.r4_rows();
    p.tail = r.u8() != 0;
    p.energy_shift = r.u8() != 0;
    p.mix = read_mix(r);
    (void)p.typed();
    return p;
}
void write(Writer& w, const NeighborListParams& p)
{
    w.f64(p.cutoff);
    w.opt(p.skin);
}
void write(Writer& w, const BondHarmonicParams& p)
{
    w.vec(p.K);
    w.vec(p.r0);
}
void write(Writer& w, const AngleHarmonicParams& p)
{
    w.vec(p.K);
    w.vec(p.theta0);
}
void write(Writer& w, const DihedralMultiHarmonicParams& p)
{
    w.u64(p.Cn.size());
    for (const auto& values : p.Cn)
        w.vec(values);
}
void write(Writer& w, const BrownianParams& p)
{
    w.f64(p.dt);
    w.f64(p.D);
    w.f64(p.temperature);
    w.u64(p.seed);
}

void write(Writer& w, const VelocityVerletParams& p) { w.f64(p.dt); }
template <DistanceConstraintAlgorithm V>
void write(Writer& w, const DistanceConstraintParams<V>& p)
{
    w.f64(p.dt);
    w.f64(p.tolerance);
    w.i32(p.max_iter);
    for (const auto* rules : {&p.bonds, &p.angles})
    {
        w.u64(rules->size());
        for (auto [type, length] : *rules)
        {
            w.i32(type);
            w.f64(length);
        }
    }
}
/// LINCS: the expansion order, then the shared constraint layout.
void write(Writer& w, const FixLincsParams& p)
{
    w.i32(p.order);
    write<DistanceConstraintAlgorithm::Lincs>(w, p);
}
/// @brief Read the shared constraint layout into
///        `Params(dt, tolerance, max_iter, extra...)`.
template <class Params, class... Extra>
Params read_constraint(Reader& r, Extra... extra)
{
    const double dt = r.f64();
    const double tolerance = r.f64();
    const int max_iter = r.i32();
    Params p(dt, tolerance, max_iter, extra...);
    for (int kind = 0; kind < 2; ++kind)
    {
        const auto count = r.u64();
        if (count > (r.size - r.at) / 12)
            throw std::runtime_error("task_codec: invalid constraint rule count");
        for (std::uint64_t i = 0; i < count; ++i)
        {
            const int type = r.i32();
            const double length = r.f64();
            if (kind == 0)
            {
                p.constrain_bond(type, length);
            }
            else
            {
                p.constrain_angle(type, length);
            }
        }
    }
    return p;
}
void write(Writer& w, const ZeroMomentumParams& p) { w.i32(p.every); }
void write(Writer& w, const KSpacePppmParams& p)
{
    if (p.staggered)
        throw std::invalid_argument("Staggered PPPM requires local execution and cannot be serialized");
    w.f64(p.alpha);
    w.f64(p.grid_spacing);
    w.i32(p.order);
    for (int n : p.mesh)
        w.i32(n);
    w.opt(p.charge_threshold);
}
void write(Writer& w, const InitVelocityParams& p)
{
    w.f64(p.temperature);
    w.u32(p.seed);
}
void write(Writer& w, const NoseHooverParams& p)
{
    w.f64(p.T_start);
    w.f64(p.tau_T);
    w.f64(p.dt);
}
void write(Writer& w, const ThermoParams& p) { w.i32(p.freq); }
// The only MD payload with a text field (the numeric `vec` fields above are
// already variable-length): `string` writes a u64 byte-count prefix followed
// by the raw bytes, so the reader knows where the filename ends and the
// cadence begins.
void write(Writer& w, const XyzRecorderParams& p)
{
    w.string(p.filename);
    w.i32(p.freq);
}
void write(Writer& w, const FixLangevinParams& p)
{
    w.f64(p.T_start);
    w.f64(p.T_stop);
    w.f64(p.damp);
    w.f64(p.dt);
    w.u32(p.seed);
}
void write(Writer& w, const FixCsvrParams& p)
{
    w.f64(p.T_start);
    w.f64(p.tau);
    w.f64(p.dt);
    w.u32(p.seed);
    w.vec_i32(p.types);
    w.u8(p.bias);
}
void write(Writer& w, const NoseHooverNhParams& p)
{
    w.f64(p.T_target);
    w.f64(p.tau_T);
    w.f64(p.P_target);
    w.f64(p.tau_P);
    w.f64(p.dt);
    w.f64(p.drag);
    w.i32(p.mtchain);
    w.i32(p.mpchain);
    for (bool axis : p.couple_axis)
        w.u8(axis ? 1 : 0);
    w.f64(p.T_stop);
}
void write(Writer& w, const ParrinelloRahmanNptParams& p)
{
    w.f64(p.T_target);
    w.f64(p.P_target);
    w.f64(p.tau_T);
    w.f64(p.tau_P);
    w.f64(p.dt);
}
void write(Writer& w, const BerendsenBarostatParams& p)
{
    w.f64(p.P_target);
    w.f64(p.tau_P);
    w.f64(p.dt);
    w.f64(p.bulk_modulus);
}
void write(Writer& w, const PairCoulCutParams& p)
{
    w.f64(p.cutoff);
    w.f64(p.s12);
    w.f64(p.s13);
    w.f64(p.s14);
    w.opt(p.coulomb);
}
void write(Writer& w, const CoulLongParams& p)
{
    w.f64(p.alpha);
    w.f64(p.cutoff);
    w.f64(p.s12);
    w.f64(p.s13);
    w.f64(p.s14);
}
// Declaration order: rows, alpha, cutoff, six special weights, the shift
// byte, r^-4 rows, tail, force- and potential-switch radii and mixing rule — `read_pair_lj_coul_long` reads the same
// sequence.
void write(Writer& w, const PairLJCutCoulLongParams& p)
{
    w.lj_rows(p.coeffs);
    w.f64(p.alpha);
    w.f64(p.cutoff);
    w.f64(p.lj12);
    w.f64(p.lj13);
    w.f64(p.lj14);
    w.f64(p.c12);
    w.f64(p.c13);
    w.f64(p.c14);
    w.u8(p.energy_shift ? 1 : 0);
    w.r4_rows(p.r4);
    w.u8(p.tail ? 1 : 0);
    w.f64(p.switch_inner);
    w.f64(p.potential_switch);
    write_mix(w, p.mix);
}
void write(Writer& w, const KSpacePmeParams& p)
{
    w.f64(p.alpha);
    w.f64(p.grid_spacing);
    w.i32(p.order);
}
void write(Writer& w, const AM1Params& p)
{
    w.i32(p.charge);
    w.i32(p.multiplicity);
    w.i32(p.max_iter);
    w.f64(p.density_tol);
    w.f64(p.energy_tol);
}
// The widest MD payload (fifteen fields) and the second one leading with a
// text field. Field order is the struct's declaration order; `bool` crosses
// as a single byte and both enum mirrors as i32, matching `read_pw` below.
void write(Writer& w, const PWParams& p)
{
    w.u64(p.potentials.size());
    for (const auto& potential : p.potentials)
    {
        w.i32(potential.atomic_number);
        w.u8(static_cast<std::uint8_t>(potential.format));
        w.string(potential.source);
    }
    w.f64(p.ecut_ry);
    for (const int points : p.k_points.mesh)
        w.i32(points);
    w.u8(p.k_points.gamma_centered ? 1 : 0);
    w.u8(p.k_points.time_reversal ? 1 : 0);
    (void)p.k_points.validate();
    w.u8(p.k_points.offsets ? 1 : 0);
    if (p.k_points.offsets)
    {
        for (int flag : *p.k_points.offsets)
            w.u8(static_cast<std::uint8_t>(flag));
    }
    w.f64(p.tol);
    w.i32(p.max_iter);
    w.f64(p.mix_beta);
    w.i32(p.pulay_depth);
    w.i32(p.xc);
    w.u8(p.spin_polarized ? 1 : 0);
    w.i32(p.multiplicity);
    w.i32(p.smearing);
    w.f64(p.degauss);
    w.i32(p.mp_order);
    w.i32(p.extra_bands);
}
// The widened real-space catalogue. Field order is each mirror's declaration
// order, which is also the constructor-argument order the materializer
// replays — so a reordered struct is a wire break and the field-exact
// roundtrip catches it. Six of the nine are "some doubles then a cutoff", so
// nothing but the component ID tells them apart on the wire.
void write(Writer& w, const PairMorseParams& p)
{
    w.f64(p.D);
    w.f64(p.alpha);
    w.f64(p.r0);
    w.f64(p.cutoff);
}
void write(Writer& w, const PairBuckParams& p)
{
    w.f64(p.A);
    w.f64(p.rho);
    w.f64(p.C);
    w.f64(p.cutoff);
}
// The widest parallel-vector payload on the wire: two integer runs (the type
// keys) followed by five double runs (the row coefficients), then the one
// shared cutoff. Each run carries its own length, so a table of N rows is
// seven counts and 7N values: the reader checks each run on its own.
void write(Writer& w, const PairBornParams& p)
{
    w.vec_i32(p.type_i);
    w.vec_i32(p.type_j);
    w.vec(p.A);
    w.vec(p.rho);
    w.vec(p.sigma);
    w.vec(p.C);
    w.vec(p.D);
    w.f64(p.cutoff);
    w.u8(p.energy_shift ? 1 : 0);
    w.u8(p.tail ? 1 : 0);
}
void write(Writer& w, const PairYukawaParams& p)
{
    w.f64(p.A);
    w.f64(p.kappa);
    w.f64(p.cutoff);
}
// Two doubles and NOTHING else — WCA's cutoff is derived (2^(1/6)·σ), not
// chosen. An appended cutoff "for symmetry" is caught by `require_end()`.
void write(Writer& w, const PairWcaParams& p)
{
    w.f64(p.epsilon);
    w.f64(p.sigma);
}
// The seed goes through `u64`, not `u32`: `cpu::PairDpd` takes a 64-bit one
// where `FixLangevin` and `FixCSVR` take 32-bit ones, so the four extra bytes
// are part of the layout even when the value is small.
void write(Writer& w, const PairDpdParams& p)
{
    w.f64(p.a);
    w.f64(p.gamma);
    w.f64(p.temperature);
    w.f64(p.cutoff);
    w.f64(p.dt);
    w.u64(p.seed);
}
void write(Writer& w, const BondFeneParams& p)
{
    w.vec(p.K);
    w.vec(p.R0);
}
// The one payload mixing a double run and an integer run: the multiplicity
// `n` is an `int` per dihedral type, so it takes `vec_i32` between the two
// double runs.
void write(Writer& w, const DihedralCharmmParams& p)
{
    w.vec(p.K);
    w.vec_i32(p.n);
    w.vec(p.delta);
    w.vec(p.weights);
    w.lj_rows(p.lj14);
}
void write(Writer& w, const ImproperHarmonicParams& p)
{
    w.vec(p.K);
    w.vec(p.chi0);
}
// One length-prefixed f64 run: the cosine style has no equilibrium angle.
void write(Writer& w, const AngleCosineParams& p) { w.vec(p.K); }
// Three doubles in x/y/z order [V/Å].
void write(Writer& w, const FixEfieldParams& p)
{
    w.f64(p.Ex);
    w.f64(p.Ey);
    w.f64(p.Ez);
}
// Declaration order: length-prefixed path, cadence, commit cadence, the
// durable byte.
void write(Writer& w, const MrecRecorderParams& p)
{
    w.string(p.path);
    w.i32(p.every);
    w.u64(p.flush_every);
    w.u8(p.durable ? 1 : 0);
}
void write(Writer& w, const LBFGSParams& p)
{
    w.i32(p.memory);
    w.f64(p.alpha0);
    w.i32(p.max_ls);
}
// The six remaining minimize optimizers. Field order is each mirror's
// declaration order, which is also the member declaration order of the C++
// class the materializer replays — so a reordered struct is a wire break, and
// is caught by the field-exact roundtrip.
void write(Writer& w, const CGParams& p) { w.f64(p.alpha0); }
void write(Writer& w, const FIREParams& p)
{
    w.f64(p.dt0);
    w.f64(p.dt_max);
    w.i32(p.n_min);
    w.f64(p.f_inc);
    w.f64(p.f_dec);
    w.f64(p.alpha0);
    w.f64(p.f_alpha);
    w.opt(p.max_step);
}
void write(Writer& w, const IsotropicCellRelaxParams& p)
{
    w.f64(p.P_target);
    w.f64(p.alpha0);
    w.f64(p.max_scale);
    w.opt(p.bulk_mod);
}
void write(Writer& w, const UniformStress& target)
{
    w.f64(target.pressure);
    for (bool active : target.axes)
        w.u8(active ? 1 : 0);
}

UniformStress read_uniform(Reader& r) { return {r.f64(), {r.u8() != 0, r.u8() != 0, r.u8() != 0}}; }

template <class Components>
Components read_pressures(Reader& r)
{
    Components result;
    for (auto& value : result)
        value = r.opt();
    return result;
}

void write(Writer& w, const AnisotropicCellRelaxParams& p)
{
    w.u8(static_cast<std::uint8_t>(p.target.index()));
    if (const auto* scalar = std::get_if<UniformStress>(&p.target))
    {
        write(w, *scalar);
    }
    else
    {
        for (auto value : std::get<StressTarget::Diagonal>(p.target))
            w.opt(value);
    }
    w.f64(p.alpha0);
    w.f64(p.max_scale);
    w.opt(p.bulk_mod);
}
void write(Writer& w, const TriclinicCellRelaxParams& p)
{
    w.f64(p.alpha0);
    w.f64(p.max_strain);
    w.opt(p.bulk_mod);
    for (auto value : p.target)
        w.opt(value);
}
void write(Writer& w, const JointIsotropicRelaxParams& p)
{
    w.f64(p.P_target);
    w.f64(p.atom_step);
    w.f64(p.alpha0);
    w.f64(p.max_scale);
    w.opt(p.bulk_mod);
}
void write(Writer& w, const ForceConvergedParams& p)
{
    w.f64(p.ftol);
    w.f64(p.rms_ftol);
    w.f64(p.max_dtol);
    w.f64(p.rms_dtol);
    w.f64(p.etol);
}
void write(Writer& w, const PressureConvergedParams& p)
{
    w.f64(p.P_target);
    w.f64(p.ptol);
}
void write(Writer& w, const StressConvergedParams& p)
{
    w.u8(static_cast<std::uint8_t>(p.target.index()));
    if (const auto* scalar = std::get_if<UniformStress>(&p.target))
        write(w, *scalar);
    if (const auto* values = std::get_if<StressTarget::Components>(&p.target))
    {
        for (auto value : *values)
            w.opt(value);
    }
    w.f64(p.stol);
}

template <typename Variant>
void write_variant(Writer& w, const Variant& params)
{
    std::visit([&](const auto& p) { write(w, p); }, params);
}

/// @brief Write the `MinimizeTask` stop policy: id then payload.
///
/// The criterion is the LAST thing the Minimize packer lays down, so the id
/// has to precede its fields — a decoder reading a fixed five doubles there
/// ends up short or long, and `require_end()` is what turns that into an error
/// instead of a silently wrong tolerance.
///
/// @param w         Byte sink.
/// @param criterion The typed stop policy of the task being packed.
void write_criterion(Writer& w, const MinimizeCriterionParams& criterion)
{
    w.u16(static_cast<std::uint16_t>(criterion_id(criterion)));
    std::visit([&](const auto& c) { write(w, c); }, criterion);
}

ComponentId decode_component_id(std::uint16_t raw)
{
    switch (raw)
    {
    case 0:
        return ComponentId::PairLJCut;
    case 1:
        return ComponentId::NeighborList;
    case 2:
        return ComponentId::BondHarmonic;
    case 3:
        return ComponentId::AngleHarmonic;
    case 4:
        return ComponentId::DihedralMultiHarmonic;
    case 5:
        return ComponentId::VelocityVerlet;
    case 6:
        return ComponentId::InitVelocity;
    case 7:
        return ComponentId::NoseHoover;
    case 8:
        return ComponentId::Thermo;
    case 9:
        return ComponentId::AM1;
    case 10:
        return ComponentId::LBFGS;
    case 11:
        return ComponentId::FixLangevin;
    case 12:
        return ComponentId::FixCSVR;
    case 13:
        return ComponentId::NoseHooverNH;
    case 14:
        return ComponentId::ParrinelloRahmanNPT;
    case 15:
        return ComponentId::BerendsenBarostat;
    case 16:
        return ComponentId::PairCoulCut;
    case 17:
        return ComponentId::CoulLong;
    case 18:
        return ComponentId::KSpacePME;
    case 19:
        return ComponentId::XyzRecorder;
    case 21:
        return ComponentId::CG;
    case 22:
        return ComponentId::FIRE;
    case 23:
        return ComponentId::IsotropicCellRelax;
    case 24:
        return ComponentId::AnisotropicCellRelax;
    case 25:
        return ComponentId::TriclinicCellRelax;
    case 26:
        return ComponentId::JointIsotropicRelax;
    case 27:
        return ComponentId::PairMorse;
    case 28:
        return ComponentId::PairBuck;
    case 29:
        return ComponentId::PairBorn;
    case 30:
        return ComponentId::PairYukawa;
    case 31:
        return ComponentId::PairWCA;
    case 32:
        return ComponentId::PairDpd;
    case 33:
        return ComponentId::BondFene;
    case 34:
        return ComponentId::DihedralCharmm;
    case 35:
        return ComponentId::ImproperHarmonic;
    case 36:
        return ComponentId::PairLJCutCoulLong;
    case 37:
        return ComponentId::AngleCosine;
    case 38:
        return ComponentId::FixEfield;
    case 39:
        return ComponentId::MrecRecorder;
    case 40:
        return ComponentId::PW;
    case 41:
        return ComponentId::FixShake;
    case 42:
        return ComponentId::FixRattle;
    case 43:
        return ComponentId::FixLincs;
    case 44:
        return ComponentId::ZeroMomentum;
    case 45:
        return ComponentId::KSpacePPPM;
    case 46:
        return ComponentId::Brownian;
    default:
        throw std::runtime_error("task_codec: unknown component_id " + std::to_string(raw));
    }
}

/// @brief Is this component id a Minimize-only one?
///
/// Seven optimizers share one home, so `wrong_task` asks this rather than
/// spelling seven `||` arms at the point where it builds the diagnostic.
///
/// @param id A decoded component id.
/// @return True for the optimizers `MinimizeTask` alone may carry.
bool is_minimize_only(ComponentId id) noexcept
{
    switch (id)
    {
    case ComponentId::LBFGS:
    case ComponentId::CG:
    case ComponentId::FIRE:
    case ComponentId::IsotropicCellRelax:
    case ComponentId::AnisotropicCellRelax:
    case ComponentId::TriclinicCellRelax:
    case ComponentId::JointIsotropicRelax:
        return true;
    default:
        return false;
    }
}

[[noreturn]] void wrong_task(ComponentId id, TaskKind target)
{
    const char* source = "MD";
    if (is_minimize_only(id))
    {
        source = "Minimize";
    }
    else if (id == ComponentId::AM1)
    {
        // Two legal homes: the whole of a SinglePoint task, and an evaluator
        // entry of an MD task (semiempirical Born-Oppenheimer dynamics).
        source = "MD/SinglePoint";
    }
    else if (id == ComponentId::PairLJCut || id == ComponentId::NeighborList)
    {
        source = "MD/Minimize";
    }
    throw std::runtime_error(std::string("task_codec: component ") + component_name(id) + " belongs to " + source +
                             ", not " + task_kind_name(target));
}

/// @brief Read the five AM1 fields in the order `write` laid them down.
///
/// Declared ahead of both readers because ID 9 decodes into two payloads —
/// the whole of a `SinglePointTask` and an evaluator entry of an `MDTask` —
/// and one reader is what keeps their field lists from drifting apart.
AM1Params read_am1(Reader& r)
{
    AM1Params p;
    p.charge = r.i32();
    p.multiplicity = r.i32();
    p.max_iter = r.i32();
    p.density_tol = r.f64();
    p.energy_tol = r.f64();
    return p;
}

/// @brief Read the fifteen plane-wave fields in the order `write` laid them
///        down.
///
/// Statement per field rather than one braced aggregate: the widest payload
/// on the wire is also the one where a silently swapped field is hardest to
/// see, and a named assignment beside its reader makes the byte layout
/// legible at the point it is decoded.
PWParams read_pw(Reader& r)
{
    PWParams p;
    const auto n = r.u64();
    if (n > 118)
        throw std::runtime_error("task_codec: too many PW potentials");
    p.potentials.reserve(static_cast<std::size_t>(n));
    for (std::uint64_t i = 0; i < n; ++i)
    {
        const int z = r.i32();
        const auto format = static_cast<PWPotentialFormat>(r.u8());
        if (format != PWPotentialFormat::gth && format != PWPotentialFormat::upf)
            throw std::runtime_error("task_codec: unknown PW potential format");
        p.potentials.push_back({z, format, r.string()});
    }
    p.ecut_ry = r.f64();
    for (int& points : p.k_points.mesh)
        points = r.i32();
    p.k_points.gamma_centered = r.u8() != 0;
    p.k_points.time_reversal = r.u8() != 0;
    const auto present = r.u8();
    if (present > 1)
        throw std::runtime_error("task_codec: invalid PW offset presence flag");
    if (present)
        p.k_points.offsets = std::array<int, 3>{r.u8(), r.u8(), r.u8()};
    (void)p.k_points.validate();
    p.tol = r.f64();
    p.max_iter = r.i32();
    p.mix_beta = r.f64();
    p.pulay_depth = r.i32();
    p.xc = r.i32();
    p.spin_polarized = r.u8() != 0;
    p.multiplicity = r.i32();
    p.smearing = r.i32();
    p.degauss = r.f64();
    p.mp_order = r.i32();
    p.extra_bands = r.i32();
    return p;
}

/// @brief Read the eight Born fields in the order `write` laid them down.
///
/// Statement per field rather than one braced aggregate, for the same reason
/// as `read_pw`: seven length-prefixed runs in a row are where a swapped pair
/// is hardest to see, and the two INTEGER runs sit next to five double ones.
///
/// @param r Byte source, positioned at the first type-key run.
/// @return The decoded parallel-vector coefficient table.
PairBornParams read_born(Reader& r)
{
    PairBornParams p;
    p.type_i = r.vec_i32();
    p.type_j = r.vec_i32();
    p.A = r.vec();
    p.rho = r.vec();
    p.sigma = r.vec();
    p.C = r.vec();
    p.D = r.vec();
    p.cutoff = r.f64();
    p.energy_shift = r.u8() != 0;
    p.tail = r.u8() != 0;
    return p;
}

/// @brief Read the fused typed LJ + Ewald real-space fields in the order
///        `write` laid them down.
PairLJCutCoulLongParams read_pair_lj_coul_long(Reader& r)
{
    PairLJCutCoulLongParams p;
    p.coeffs = r.lj_rows();
    p.alpha = r.f64();
    p.cutoff = r.f64();
    p.lj12 = r.f64();
    p.lj13 = r.f64();
    p.lj14 = r.f64();
    p.c12 = r.f64();
    p.c13 = r.f64();
    p.c14 = r.f64();
    p.energy_shift = r.u8() != 0;
    p.r4 = r.r4_rows();
    p.tail = r.u8() != 0;
    p.switch_inner = r.f64();
    p.potential_switch = r.f64();
    p.mix = read_mix(r);
    return p;
}

MDComponentParams read_md_params(Reader& r, ComponentId id)
{
    switch (id)
    {
    case ComponentId::PairLJCut:
        return read_pair_lj(r);
    case ComponentId::NeighborList:
        return NeighborListParams{r.f64(), r.opt()};
    case ComponentId::BondHarmonic:
        return BondHarmonicParams{r.vec(), r.vec()};
    case ComponentId::AngleHarmonic:
        return AngleHarmonicParams{r.vec(), r.vec()};
    case ComponentId::DihedralMultiHarmonic: {
        DihedralMultiHarmonicParams p;
        const std::uint64_t n = r.u64();
        if (n > r.size - r.at)
            throw std::runtime_error("task_codec: implausible dihedral coefficient count");
        p.Cn.reserve(static_cast<std::size_t>(n));
        for (std::uint64_t i = 0; i < n; ++i)
            p.Cn.push_back(r.vec());
        return p;
    }
    case ComponentId::Brownian:
        return BrownianParams{r.f64(), r.f64(), r.f64(), r.u64()};
    case ComponentId::VelocityVerlet:
        return VelocityVerletParams{r.f64()};
    case ComponentId::InitVelocity:
        return InitVelocityParams{r.f64(), r.u32()};
    case ComponentId::FixShake:
        return read_constraint<FixShakeParams>(r);
    case ComponentId::FixRattle:
        return read_constraint<FixRattleParams>(r);
    case ComponentId::FixLincs: {
        const int order = r.i32();
        return read_constraint<FixLincsParams>(r, order);
    }
    case ComponentId::ZeroMomentum:
        return ZeroMomentumParams{r.i32()};
    case ComponentId::KSpacePPPM:
        return KSpacePppmParams{r.f64(), r.f64(), r.i32(), {r.i32(), r.i32(), r.i32()}, r.opt()};
    case ComponentId::NoseHoover:
        return NoseHooverParams{r.f64(), r.f64(), r.f64()};
    case ComponentId::Thermo:
        return ThermoParams{r.i32()};
    case ComponentId::XyzRecorder:
        // Braced init: the field reads are sequenced left to right, so the
        // length-prefixed filename is consumed before the cadence.
        return XyzRecorderParams{r.string(), r.i32()};
    case ComponentId::FixLangevin:
        return FixLangevinParams{r.f64(), r.f64(), r.f64(), r.f64(), r.u32()};
    case ComponentId::FixCSVR:
        // Braced init: the field reads are sequenced left to right.
        return FixCsvrParams{r.f64(), r.f64(), r.f64(), r.u32(), r.vec_i32(), r.u8()};
    case ComponentId::NoseHooverNH:
        return NoseHooverNhParams{r.f64(), r.f64(), r.f64(),
                                  r.f64(), r.f64(), r.f64(),
                                  r.i32(), r.i32(), {r.u8() != 0, r.u8() != 0, r.u8() != 0},
                                  r.f64()};
    case ComponentId::ParrinelloRahmanNPT:
        return ParrinelloRahmanNptParams{r.f64(), r.f64(), r.f64(), r.f64(), r.f64()};
    case ComponentId::BerendsenBarostat:
        return BerendsenBarostatParams{r.f64(), r.f64(), r.f64(), r.f64()};
    case ComponentId::PairCoulCut:
        return PairCoulCutParams{r.f64(), r.f64(), r.f64(), r.f64(), r.opt()};
    case ComponentId::CoulLong:
        return CoulLongParams{r.f64(), r.f64(), r.f64(), r.f64(), r.f64()};
    case ComponentId::KSpacePME:
        return KSpacePmeParams{r.f64(), r.f64(), r.i32()};
    case ComponentId::AM1:
        return read_am1(r);
    case ComponentId::PW:
        return read_pw(r);
    // The widened real-space catalogue. Braced init throughout: the field
    // reads of a braced-init-list are sequenced left to right, so the
    // declaration order below IS the byte order `write` laid down.
    case ComponentId::PairMorse:
        return PairMorseParams{r.f64(), r.f64(), r.f64(), r.f64()};
    case ComponentId::PairBuck:
        return PairBuckParams{r.f64(), r.f64(), r.f64(), r.f64()};
    case ComponentId::PairBorn:
        return read_born(r);
    case ComponentId::PairYukawa:
        return PairYukawaParams{r.f64(), r.f64(), r.f64()};
    case ComponentId::PairWCA:
        return PairWcaParams{r.f64(), r.f64()};
    case ComponentId::PairDpd:
        return PairDpdParams{r.f64(), r.f64(), r.f64(), r.f64(), r.f64(), r.u64()};
    case ComponentId::BondFene:
        return BondFeneParams{r.vec(), r.vec()};
    case ComponentId::DihedralCharmm:
        return DihedralCharmmParams{r.vec(), r.vec_i32(), r.vec(), r.vec(), r.lj_rows()};
    case ComponentId::ImproperHarmonic:
        return ImproperHarmonicParams{r.vec(), r.vec()};
    case ComponentId::PairLJCutCoulLong:
        return read_pair_lj_coul_long(r);
    case ComponentId::AngleCosine:
        return AngleCosineParams{r.vec()};
    case ComponentId::FixEfield:
        return FixEfieldParams{r.f64(), r.f64(), r.f64()};
    case ComponentId::MrecRecorder:
        // Braced init: reads sequenced left to right, as `write` laid them.
        return MrecRecorderParams{r.string(), r.i32(), r.u64(), r.u8() != 0};
    // Every Minimize-only optimizer shares one refusal arm: naming one in an
    // MD payload is a wrong-home error, not an unknown component.
    case ComponentId::LBFGS:
    case ComponentId::CG:
    case ComponentId::FIRE:
    case ComponentId::IsotropicCellRelax:
    case ComponentId::AnisotropicCellRelax:
    case ComponentId::TriclinicCellRelax:
    case ComponentId::JointIsotropicRelax:
        wrong_task(id, TaskKind::MD);
    }
    throw std::runtime_error("task_codec: invalid MD component id");
}

AnisotropicCellRelaxParams read_anisotropic_relax(Reader& r)
{
    AnisotropicCellRelaxParams p;
    switch (r.u8())
    {
    case 0:
        p.target = read_uniform(r);
        break;
    case 1:
        p.target = read_pressures<StressTarget::Diagonal>(r);
        break;
    default:
        throw std::runtime_error("task_codec: unknown normal stress target");
    }
    p.alpha0 = r.f64();
    p.max_scale = r.f64();
    p.bulk_mod = r.opt();
    return p;
}

MinimizeComponentParams read_minimize_params(Reader& r, ComponentId id)
{
    switch (id)
    {
    case ComponentId::PairLJCut:
        return read_pair_lj(r);
    case ComponentId::NeighborList:
        return NeighborListParams{r.f64(), r.opt()};
    case ComponentId::LBFGS:
        return LBFGSParams{r.i32(), r.f64(), r.i32()};
    case ComponentId::CG:
        return CGParams{r.f64()};
    case ComponentId::FIRE:
        return FIREParams{r.f64(), r.f64(), r.i32(), r.f64(), r.f64(), r.f64(), r.f64(), r.opt()};
    case ComponentId::IsotropicCellRelax:
        return IsotropicCellRelaxParams{r.f64(), r.f64(), r.f64(), r.opt()};
    case ComponentId::AnisotropicCellRelax:
        return read_anisotropic_relax(r);
    case ComponentId::TriclinicCellRelax:
        return TriclinicCellRelaxParams{r.f64(), r.f64(), r.opt(), read_pressures<StressTarget::Components>(r)};
    case ComponentId::JointIsotropicRelax:
        return JointIsotropicRelaxParams{r.f64(), r.f64(), r.f64(), r.f64(), r.opt()};
    default:
        wrong_task(id, TaskKind::Minimize);
    }
}

StressConvergedParams read_stress_converged(Reader& r)
{
    StressConvergedParams p;
    switch (r.u8())
    {
    case 0:
        break;
    case 1:
        p.target = read_uniform(r);
        break;
    case 2:
        p.target = read_pressures<StressTarget::Components>(r);
        break;
    default:
        throw std::runtime_error("task_codec: unknown stress target");
    }
    p.stol = r.f64();
    return p;
}

/// @brief Read the `MinimizeTask` stop policy written by `write_criterion`.
///
/// Dispatches on the leading `u16`: `PressureConverged` and the first two
/// `ForceConverged` tolerances are both "two doubles", so an id that was
/// written but ignored would decode a pressure test back as a force test with
/// entirely plausible numbers.
///
/// @param r Byte source, positioned at the criterion id.
/// @return The decoded criterion alternative.
/// @throws std::runtime_error On an unknown criterion id.
MinimizeCriterionParams read_criterion(Reader& r)
{
    const std::uint16_t raw = r.u16();
    switch (raw)
    {
    case 0:
        return ForceConvergedParams{r.f64(), r.f64(), r.f64(), r.f64(), r.f64()};
    case 1:
        return PressureConvergedParams{r.f64(), r.f64()};
    case 2:
        return read_stress_converged(r);
    default:
        throw std::runtime_error("task_codec: unknown minimize criterion_id " + std::to_string(raw));
    }
}

template <typename Phase>
Phase read_phase(Reader& r, const char* domain)
{
    const std::uint32_t slot = r.u32();
    if (slot >= static_cast<std::uint32_t>(ATV::slot_count<Phase>()))
        throw std::runtime_error("task_codec: phase slot " + std::to_string(slot) + " out of range for " + domain);
    return static_cast<Phase>(slot);
}

void write_header(Writer& w, const char (&magic)[4]) { w.raw(magic); }

void read_header(Reader& r, const char (&magic)[4])
{
    char actual[4];
    for (char& byte : actual)
        byte = static_cast<char>(r.u8());
    if (std::memcmp(actual, magic, sizeof(actual)) != 0)
        throw std::runtime_error("task_codec: bad magic");
}

/// unit style byte (`units::Style`).
units::Style read_units(Reader& r)
{
    const std::uint8_t raw = r.u8();
    if (raw >= units::kStyleCount)
        throw std::runtime_error("task_codec: unknown units style " + std::to_string(raw));
    return static_cast<units::Style>(raw);
}

} // namespace

std::vector<std::byte> pack(const TaskSpec& spec)
{
    std::vector<std::byte> out;
    Writer w{out};
    write_header(w, kTaskMagic);
    w.u8(static_cast<std::uint8_t>(spec.kind()));

    if (spec.kind() == TaskKind::MD)
    {
        const auto& task = spec.md();
        w.u8(static_cast<std::uint8_t>(task.units));
        w.u32(static_cast<std::uint32_t>(task.entries.size()));
        for (const auto& entry : task.entries)
        {
            w.u16(static_cast<std::uint16_t>(component_id(entry.params)));
            w.u8(entry.binding ? 1 : 0);
            if (entry.binding)
            {
                w.u32(static_cast<std::uint32_t>(ATV::slot_of(entry.binding->phase)));
                w.i32(entry.binding->order);
            }
            write_variant(w, entry.params);
        }
        w.i64(task.n_steps);
        w.u64(task.capture_buffer_bytes);
    }
    else if (spec.kind() == TaskKind::SinglePoint)
    {
        w.u8(static_cast<std::uint8_t>(spec.single_point().units));
        w.u16(static_cast<std::uint16_t>(ComponentId::AM1));
        write(w, spec.single_point().evaluator);
    }
    else
    {
        const auto& task = spec.minimize();
        w.u8(static_cast<std::uint8_t>(task.units));
        w.u32(static_cast<std::uint32_t>(task.entries.size()));
        for (const auto& entry : task.entries)
        {
            w.u16(static_cast<std::uint16_t>(component_id(entry.params)));
            w.u8(entry.binding ? 1 : 0);
            if (entry.binding)
            {
                w.u32(static_cast<std::uint32_t>(ATV::slot_of(entry.binding->phase)));
                w.i32(entry.binding->order);
            }
            write_variant(w, entry.params);
        }
        w.i64(task.max_iter);
        write_criterion(w, task.convergence);
    }
    return out;
}

TaskSpec unpack(const std::byte* data, std::size_t size)
{
    Reader r{data, size};
    read_header(r, kTaskMagic);
    const std::uint8_t raw_kind = r.u8();
    if (raw_kind > static_cast<std::uint8_t>(TaskKind::Minimize))
        throw std::runtime_error("task_codec: unknown task_kind " + std::to_string(raw_kind));
    const auto kind = static_cast<TaskKind>(raw_kind);

    if (kind == TaskKind::MD)
    {
        MDTask task;
        task.units = read_units(r);
        const std::uint32_t count = r.u32();
        task.entries.reserve(count);
        for (std::uint32_t i = 0; i < count; ++i)
        {
            const ComponentId id = decode_component_id(r.u16());
            std::optional<MDBinding> binding;
            if (r.u8() != 0)
                binding = MDBinding{read_phase<ATV::md::Phase>(r, "md::Phase"), r.i32()};
            task.entries.push_back(MDComponentEntry{read_md_params(r, id), binding});
        }
        task.n_steps = r.i64();
        task.capture_buffer_bytes = r.u64();
        r.require_end();
        return TaskSpec(std::move(task));
    }

    if (kind == TaskKind::SinglePoint)
    {
        const auto style = read_units(r);
        const ComponentId id = decode_component_id(r.u16());
        if (id != ComponentId::AM1)
            wrong_task(id, TaskKind::SinglePoint);
        SinglePointTask task{read_am1(r), style};
        r.require_end();
        return TaskSpec(task);
    }

    MinimizeTask task;
    task.units = read_units(r);
    const std::uint32_t count = r.u32();
    task.entries.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i)
    {
        const ComponentId id = decode_component_id(r.u16());
        std::optional<MinimizeBinding> binding;
        if (r.u8() != 0)
            binding = MinimizeBinding{read_phase<ATV::minimizer::Phase>(r, "minimizer::Phase"), r.i32()};
        task.entries.push_back(MinimizeComponentEntry{read_minimize_params(r, id), binding});
    }
    task.max_iter = r.i64();
    task.convergence = read_criterion(r);
    r.require_end();
    return TaskSpec(std::move(task));
}

std::vector<std::byte> pack_result(const TaskResult& result)
{
    std::vector<std::byte> out;
    Writer w{out};
    write_header(w, kResultMagic);
    w.i64(result.iterations);
    w.u8(result.converged ? 1 : 0);
    w.string(result.stop_reason);
    return out;
}

TaskResult unpack_result(const std::byte* data, std::size_t size)
{
    Reader r{data, size};
    read_header(r, kResultMagic);
    TaskResult result;
    result.iterations = r.i64();
    const std::uint8_t converged = r.u8();
    if (converged > 1)
        throw std::runtime_error("task_codec: TaskResult converged byte is not boolean");
    result.converged = converged != 0;
    result.stop_reason = r.string();
    r.require_end();
    return result;
}

} // namespace ATV::cpu::task
