/// @brief Select the cubic charge expansion independently of hydrogen damping.
/// @param order Full (default) or diagonal. For electron excess q, diagonal
///        gives E3 = sum(U' q^3)/6 and a local potential U' q^2/2.
/// @throws std::invalid_argument for diagonal order with MioSketch.
void set_third_order(DftbThirdOrder order);
/// @return Selected cubic approximation.
[[nodiscard]] DftbThirdOrder third_order() const { return third_order_; }

/// @brief Analytic mechanical stress of a periodic ThreeOb cell at fixed fractional k points.
/// @param frame Atomic numbers, positions and periodic cell in Frame units.
/// Replaces energy, gross charges and the extensive virial (stress times volume)
/// in Frame units. Leaves nuclear forces unchanged.
/// @return Minus the Mermin free energy derivative with respect to strain per volume in
/// Frame pressure units (eV/Å³ for electronic), ordered xx, yy, zz, xy, xz, yz.
/// @throws std::invalid_argument for a cluster or MioSketch.
std::array<double, 6> calc_stress(Frame& frame);
