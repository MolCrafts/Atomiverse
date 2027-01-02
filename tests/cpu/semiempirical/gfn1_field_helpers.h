#pragma once

#include <array>

namespace atv_test::semiempirical
{
// tblite 0.8.0 Calculator("GFN1-xTB"), neutral singlet H2O, 0 K, max-iter 250.
// O (0,0,0), H (0.96,0,0), H (-0.24,0.93,0.10) Angstrom, same origin throughout.
// add("electric-field", F) in atomic units. Accuracy 5e-4 (1e-8 e RMS,
// here max shell residual 1e-8 e), checked again at 5e-5. Result energy
// relative to F=0 [eV], charges [e], negative gradient [eV/Angstrom].
// 27.211386245988 eV/Eh and 1.8897261245650618 Bohr/Angstrom.
struct Gfn1FieldReference
{
    std::array<double, 3> field;
    double shift;
    double charge[3];
    double force[3][3];
};
inline constexpr Gfn1FieldReference gfn1_fields[] = {{{0.002, 0., 0.},
                                                      -0.03750370999,
                                                      {-0.669267601, 0.336904830, 0.332362770},
                                                      {{0.044281268, 0.480201205, 0.051634538},
                                                       {-0.010910227, -0.161791824, -0.017396970},
                                                       {-0.033371041, -0.318409381, -0.034237568}}},
                                                     {{-0.002, 0., 0.},
                                                      0.03716889860,
                                                      {-0.665650154, 0.331206842, 0.334443312},
                                                      {{0.173138116, 0.491563269, 0.052856265},
                                                       {-0.051020866, -0.152887653, -0.016439533},
                                                       {-0.122117250, -0.338675616, -0.036416733}}},
                                                     {{0., 0.001, 0.002},
                                                      -0.02919979200,
                                                      {-0.668894531, 0.333855973, 0.335038559},
                                                      {{0.105704842, 0.455840626, -0.048948587},
                                                       {-0.029097546, -0.135008668, 0.034466000},
                                                       {-0.076607296, -0.320831958, 0.014482587}}},
                                                     {{0., -0.001, -0.002},
                                                      0.02908980932,
                                                      {-0.666028314, 0.334263646, 0.331764668},
                                                      {{0.112536421, 0.515729107, 0.153119363},
                                                       {-0.033811652, -0.179741348, -0.068351931},
                                                       {-0.078724769, -0.335987759, -0.084767432}}}};
} // namespace atv_test::semiempirical
