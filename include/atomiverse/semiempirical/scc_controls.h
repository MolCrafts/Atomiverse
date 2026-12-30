/// @file semiempirical/scc_controls.h
/// @brief Convergence controls that every self-consistent-charge method has.
#pragma once

namespace ATV::semiempirical
{

/// @brief Tolerance, iteration cap and charge mixing of an SCC loop.
///
/// Public base of the DFTB and xTB methods on both backends. A method gives its
/// name, for the error messages, and its own defaults.
class SccControls
{
  public:
    /// @brief Set when the charges count as converged.
    /// @param tol Largest accepted change of a charge between input and output
    ///        of one iteration [e], finite and > 0. Default 1e-8.
    /// @throws std::invalid_argument when `tol` is out of range.
    void set_convergence(double tol);
    /// @brief Convergence tolerance.
    /// @return Largest accepted charge change [e].
    [[nodiscard]] double tol() const { return tol_; }

    /// @brief Set the iteration cap. A solve that reaches it throws.
    /// @param max_iter Iterations, >= 1.
    /// @throws std::invalid_argument when `max_iter` is below 1.
    void set_max_iter(int max_iter);
    /// @brief Iteration cap.
    /// @return Iterations.
    [[nodiscard]] int max_iter() const { return max_iter_; }

    /// @brief Set the relaxation of the Anderson charge mixing.
    /// @param fraction Share β of the output charges in the next input, in (0, 1].
    /// @throws std::invalid_argument when `fraction` is out of range.
    void set_mixing(double fraction);
    /// @brief Mixing fraction.
    /// @return β (dimensionless).
    [[nodiscard]] double mix_beta() const { return mix_beta_; }

  protected:
    /// @param method Class name for the error messages, a string literal.
    /// @param max_iter Default iteration cap of the method.
    /// @param mix_beta Default mixing fraction of the method.
    SccControls(const char* method, int max_iter, double mix_beta)
        : method_(method), max_iter_(max_iter), mix_beta_(mix_beta)
    {
    }
    SccControls(const SccControls&) = default;
    SccControls(SccControls&&) = default;
    SccControls& operator=(const SccControls&) = default;
    SccControls& operator=(SccControls&&) = default;
    ~SccControls() = default;

    /// @brief Refuse a change while prepared state holds the old values.
    /// @throws std::logic_error from a method whose loop is already compiled.
    virtual void require_changeable_() const {}
    /// @brief Invalidate results only after a validated change.
    virtual void on_controls_changed_() {}

  private:
    const char* method_;
    double tol_ = 1e-8;
    int max_iter_;
    double mix_beta_;
};

} // namespace ATV::semiempirical
