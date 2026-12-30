/// @file cpu/io/lammps_coeffs.cpp
/// @brief LAMMPS coefficient-file parser (values in the file's own units).

#include "atomiverse/cpu/io/lammps_coeffs.h"
#include "atomiverse/core/units.h"

#include <algorithm>
#include <format>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ATV::cpu
{

namespace
{

/// The file gives angles in degrees (`angle_coeff`, `dihedral_coeff` phases)
/// and the tables hold radians; this is that conversion, not a unit style
/// conversion.
double deg2rad(double deg) { return deg * ATV::units::kDegreeInRad; }

/// Split one line into whitespace tokens, dropping `#` comments.
std::vector<std::string> tokenize(const std::string& line)
{
    std::vector<std::string> toks;
    std::istringstream iss(line);
    std::string t;
    while (iss >> t)
    {
        if (t[0] == '#')
            break;
        toks.push_back(t);
    }
    return toks;
}

/// Grow `v` so index `t` is addressable, filling with `fill`.
template <typename T>
void ensure_size(std::vector<T>& v, int t, const T& fill)
{
    if (static_cast<int>(v.size()) <= t)
        v.resize(static_cast<std::size_t>(t) + 1, fill);
}

/// Reads one coefficient file, one method per command.
class CoeffReader
{
  public:
    explicit CoeffReader(const std::string& path) : path_(path) {}

    LammpsCoeffs read()
    {
        std::ifstream in(path_);
        if (!in)
            throw std::runtime_error(std::format("load_lammps_coeffs({}): cannot open file", path_));
        std::string line;
        while (std::getline(in, line))
        {
            ++line_;
            words_ = tokenize(line);
            if (!words_.empty())
                command_();
        }
        return std::move(out_);
    }

  private:
    [[nodiscard]] std::string located_(std::string_view message) const
    {
        return std::format("load_lammps_coeffs({}): line {}: {}", path_, line_, message);
    }
    /// The line is malformed.
    [[noreturn]] void malformed_(std::string_view message) const { throw std::runtime_error(located_(message)); }
    /// The line is valid, but asks for something this engine does not have.
    [[noreturn]] void unsupported_(std::string_view message) const { throw std::invalid_argument(located_(message)); }

    void need_(std::size_t n) const
    {
        if (words_.size() < n)
            malformed_(std::format("'{}' needs at least {} arguments", words_[0], n - 1));
    }

    [[nodiscard]] double number_(std::size_t i) const
    {
        const std::string& word = words_[i];
        try
        {
            std::size_t pos = 0;
            const double v = std::stod(word, &pos);
            if (pos != word.size())
                malformed_(std::format("trailing characters in number '{}'", word));
            return v;
        }
        catch (const std::logic_error&)
        {
            malformed_(std::format("expected a number, got '{}'", word));
        }
    }

    /// 0-based type of the 1-based id in word `i`.
    [[nodiscard]] int type_(std::size_t i) const
    {
        const double v = number_(i);
        const int t = static_cast<int>(v);
        if (t < 1 || static_cast<double>(t) != v)
            malformed_(std::format("type id must be a positive integer, got '{}'", words_[i]));
        return t - 1;
    }

    void command_()
    {
        const std::string& cmd = words_[0];
        if (cmd == "pair_style")
        {
            pair_style_();
        }
        else if (cmd == "pair_coeff")
        {
            pair_coeff_();
        }
        else if (cmd == "bond_style" || cmd == "angle_style")
        {
            harmonic_style_();
        }
        else if (cmd == "bond_coeff")
        {
            bond_coeff_();
        }
        else if (cmd == "angle_coeff")
        {
            angle_coeff_();
        }
        else if (cmd == "dihedral_style")
        {
            dihedral_style_();
        }
        else if (cmd == "dihedral_coeff")
        {
            dihedral_coeff_();
        }
        else if (cmd == "improper_style")
        {
            improper_style_();
        }
        else if (cmd == "improper_coeff")
        {
            improper_coeff_();
        }
        else if (cmd == "special_bonds")
        {
            special_bonds_();
        }
        else if (cmd == "kspace_style")
        {
            kspace_style_();
        }
        else if (cmd == "pair_modify")
        {
            pair_modify_();
        }
        else
        {
            out_.skipped.push_back(cmd);
        }
    }

    void pair_style_()
    {
        need_(2);
        const std::string& style = words_[1];
        out_.pair_style = style;
        if (style != "lj/cut" && style != "lj/cut/coul/long" && style != "lj/cut/coul/cut")
        {
            unsupported_(std::format(
                "unsupported pair_style '{}' — supported: lj/cut, lj/cut/coul/cut, lj/cut/coul/long", style));
        }
        if (words_.size() > 2)
            out_.pair_cut_lj = number_(2);
        out_.pair_cut_coul = words_.size() > 3 ? number_(3) : out_.pair_cut_lj;
    }

    /// pair_coeff i j eps sigma [cut_lj]
    void pair_coeff_()
    {
        need_(5);
        const int ti = type_(1);
        const int tj = type_(2);
        if (words_.size() > 6)
            malformed_("'pair_coeff' with a per-pair Coulomb cutoff is not supported");
        LJTypeCoeff row{ti, tj, number_(3), number_(4)};
        if (words_.size() == 6)
            row.cutoff = number_(5);
        out_.lj.push_back(row);
    }

    void harmonic_style_() const
    {
        need_(2);
        if (words_[1] != "harmonic")
            unsupported_(std::format("unsupported {} '{}' — only harmonic", words_[0], words_[1]));
    }

    void bond_coeff_()
    {
        need_(4);
        const int t = type_(1);
        ensure_size(out_.bond_K, t, 0.0);
        ensure_size(out_.bond_r0, t, 0.0);
        out_.bond_K[t] = number_(2);
        out_.bond_r0[t] = number_(3);
    }

    void angle_coeff_()
    {
        need_(4);
        const int t = type_(1);
        ensure_size(out_.angle_K, t, 0.0);
        ensure_size(out_.angle_theta0, t, 0.0);
        out_.angle_K[t] = number_(2);
        out_.angle_theta0[t] = deg2rad(number_(3));
    }

    static bool supported_dihedral_(std::string_view style)
    {
        return style == "charmm" || style == "multi/harmonic" || style == "fourier";
    }

    void dihedral_style_()
    {
        need_(2);
        const std::string& style = words_[1];
        if (style == "hybrid")
        {
            dihedral_hybrid_ = true;
            for (std::size_t i = 2; i < words_.size(); ++i)
            {
                if (!supported_dihedral_(words_[i]))
                {
                    unsupported_(std::format(
                        "unsupported hybrid dihedral member '{}' — only charmm, multi/harmonic, fourier", words_[i]));
                }
            }
            return;
        }
        if (!supported_dihedral_(style))
        {
            unsupported_(std::format(
                "unsupported dihedral_style '{}' — only charmm, multi/harmonic, fourier, or hybrid", style));
        }
        dihedral_default_ = style;
    }

    void dihedral_coeff_()
    {
        need_(3);
        const int t = type_(1);
        // A hybrid row names its style before the coefficients.
        const std::string style = dihedral_hybrid_ ? words_[2] : dihedral_default_;
        const std::size_t first = dihedral_hybrid_ ? 3 : 2;
        // Both tables always cover every dihedral type; the style that
        // does not own type t keeps exact-zero coefficients there.
        ensure_size(out_.dihedral_charmm_K, t, 0.0);
        ensure_size(out_.dihedral_charmm_n, t, 1);
        ensure_size(out_.dihedral_charmm_delta, t, 0.0);
        ensure_size(out_.dihedral_multi_Cn, t, {0.0});
        ensure_size(out_.dihedral_fourier, t, {});
        if (style == "fourier")
        {
            fourier_coeff_(t, first);
        }
        else if (style == "charmm")
        {
            charmm_coeff_(t, first);
        }
        else if (style == "multi/harmonic")
        {
            multi_harmonic_coeff_(t, first);
        }
        else
        {
            unsupported_(std::format("dihedral_coeff style '{}' — only charmm, multi/harmonic, fourier", style));
        }
    }

    /// m K1 n1 d1 ... Km nm dm
    void fourier_coeff_(int t, std::size_t first)
    {
        if (words_.size() < first + 1)
            malformed_("dihedral_coeff fourier needs m");
        const double m = number_(first);
        if (m < 1 || m != static_cast<int>(m))
            malformed_("fourier term count m must be a positive integer");
        const auto nterm = static_cast<std::size_t>(m);
        if (words_.size() != first + 1 + 3 * nterm)
            malformed_("dihedral_coeff fourier needs exactly m triples K n d");
        std::vector<TorsionTerm> terms;
        for (std::size_t k = 0; k < nterm; ++k)
        {
            const std::size_t b = first + 1 + 3 * k;
            const double n = number_(b + 1);
            if (n < 0 || n != static_cast<int>(n))
                malformed_("fourier multiplicity must be a non-negative integer");
            terms.push_back(TorsionTerm{number_(b), static_cast<int>(n), deg2rad(number_(b + 2))});
        }
        out_.dihedral_fourier[t] = std::move(terms);
        out_.has_fourier = true;
    }

    /// K n d weight
    void charmm_coeff_(int t, std::size_t first)
    {
        if (words_.size() < first + 4)
            malformed_("dihedral_coeff charmm needs K n d weight");
        const double K = number_(first);
        const double n = number_(first + 1);
        const double d = number_(first + 2);
        const double w = number_(first + 3);
        if (w != 0.0)
        {
            unsupported_("charmm 1-4 weight must be 0 (scaling lives on special_bonds / the pair style)");
        }
        if (n < 1 || n != static_cast<int>(n))
            malformed_("charmm multiplicity must be a positive integer");
        out_.dihedral_charmm_K[t] = K;
        out_.dihedral_charmm_n[t] = static_cast<int>(n);
        out_.dihedral_charmm_delta[t] = deg2rad(d);
        out_.has_charmm = true;
    }

    void multi_harmonic_coeff_(int t, std::size_t first)
    {
        std::vector<double> Cn;
        for (std::size_t i = first; i < words_.size(); ++i)
            Cn.push_back(number_(i));
        if (Cn.empty())
            malformed_("dihedral_coeff multi/harmonic needs at least one An coefficient");
        out_.dihedral_multi_Cn[t] = std::move(Cn);
        out_.has_multi = true;
    }

    void improper_style_()
    {
        need_(2);
        if (words_[1] != "cvff")
            unsupported_(std::format("unsupported improper_style '{}' — only cvff", words_[1]));
        out_.has_improper_cvff = true;
    }

    void improper_coeff_()
    {
        if (!out_.has_improper_cvff)
            malformed_("improper_coeff before improper_style cvff");
        if (words_.size() != 5)
            malformed_("improper_coeff cvff needs K d n");
        const int t = type_(1);
        const double d = number_(3);
        const double n = number_(4);
        if (d != 1.0 && d != -1.0)
            malformed_("cvff d must be +1 or -1");
        if (n < 0 || n > 6 || n != static_cast<int>(n))
            malformed_("cvff n must be an integer in [0, 6]");
        ensure_size(out_.improper_K, t, 0.0);
        ensure_size(out_.improper_d, t, 1);
        ensure_size(out_.improper_n, t, 0);
        out_.improper_K[t] = number_(2);
        out_.improper_d[t] = static_cast<int>(d);
        out_.improper_n[t] = static_cast<int>(n);
    }

    /// `amber`, or triples of weights: lj a b c / coul d e f / lj/coul a b c
    void special_bonds_()
    {
        need_(2);
        out_.has_special = true;
        if (words_[1] == "amber")
        {
            out_.special_lj[0] = out_.special_lj[1] = 0.0;
            out_.special_lj[2] = 0.5;
            out_.special_coul[0] = out_.special_coul[1] = 0.0;
            out_.special_coul[2] = 5.0 / 6.0;
            return;
        }
        for (std::size_t i = 1; i < words_.size(); i += 4)
        {
            const std::string& kw = words_[i];
            if (kw != "lj" && kw != "coul" && kw != "lj/coul")
                malformed_(std::format("unsupported special_bonds keyword '{}'", kw));
            if (i + 3 >= words_.size())
                malformed_(std::format("special_bonds {} needs three weights", kw));
            const double w[] = {number_(i + 1), number_(i + 2), number_(i + 3)};
            if (kw != "coul")
                std::ranges::copy(w, out_.special_lj);
            if (kw != "lj")
                std::ranges::copy(w, out_.special_coul);
        }
    }

    void kspace_style_()
    {
        need_(2);
        out_.kspace_style = words_[1];
        if (words_.size() > 2)
            out_.kspace_accuracy = number_(2);
    }

    void pair_modify_()
    {
        for (std::size_t i = 1; i < words_.size(); i += 2)
        {
            const std::string& key = words_[i];
            if (i + 1 >= words_.size())
                malformed_(std::format("pair_modify {} needs a value", key));
            const std::string& val = words_[i + 1];
            if (key == "tail")
            {
                out_.tail_correction = (val == "yes");
            }
            else if (key == "shift")
            {
                out_.has_shift = true;
                out_.energy_shift = (val == "yes");
            }
            else if (key != "mix")
            {
                malformed_(std::format("unsupported pair_modify keyword '{}'", key));
            }
            else if (val != "arithmetic")
            {
                unsupported_(std::format("pair_modify mix {} — this reader accepts mix arithmetic (Lorentz-Berthelot) "
                                         "only; give every i j pair_coeff explicitly instead",
                                         val));
            }
        }
    }

    const std::string& path_;
    int line_ = 0;
    std::vector<std::string> words_;
    LammpsCoeffs out_;
    std::string dihedral_default_; ///< Style of the rows of a file that is not hybrid.
    bool dihedral_hybrid_ = false;
};

} // namespace

LammpsCoeffs load_lammps_coeffs(const std::string& path) { return CoeffReader(path).read(); }

} // namespace ATV::cpu

namespace ATV::units
{
cpu::LammpsCoeffs convert(cpu::LammpsCoeffs out, const PhysicalUnits& source, const PhysicalUnits& target)
{
    const Conversion energy(source.energy(), target.energy());
    const Conversion length(source.length(), target.length());
    const Conversion stiffness(source.energy() / (source.length() * source.length()),
                               target.energy() / (target.length() * target.length()));
    out.pair_cut_lj = length(out.pair_cut_lj);
    out.pair_cut_coul = length(out.pair_cut_coul);
    for (auto& row : out.lj)
    {
        row.epsilon = energy(row.epsilon);
        row.sigma = length(row.sigma);
        if (row.cutoff)
            row.cutoff = length(*row.cutoff);
    }
    for (auto& value : out.bond_K)
        value = stiffness(value);
    for (auto& value : out.bond_r0)
        value = length(value);
    for (auto* values : {&out.angle_K, &out.dihedral_charmm_K, &out.improper_K})
    {
        for (auto& value : *values)
            value = energy(value);
    }
    for (auto& row : out.dihedral_multi_Cn)
    {
        for (auto& value : row)
            value = energy(value);
    }
    for (auto& row : out.dihedral_fourier)
    {
        for (auto& term : row)
            term.K = energy(term.K);
    }
    return out;
}
} // namespace ATV::units
namespace ATV::cpu
{
LammpsCoeffs load_lammps_coeffs(const std::string& path, const units::PhysicalUnits& source,
                                const units::PhysicalUnits& target)
{
    return units::convert(load_lammps_coeffs(path), source, target);
}
} // namespace ATV::cpu
