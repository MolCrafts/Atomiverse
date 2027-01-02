/// @file cuda/semiempirical/internal/gfn2_geometry.cuh
/// @brief Molecular GFN2-xTB data shared by geometry and the SCC loop.
#pragma once
#include "atomiverse/cuda/component/component.cuh"
#include <memory>

namespace ATV::cuda::semiempirical::internal
{
struct Gfn2Data
{
    struct Atom
    {
        int z, first_shell, first_ao;
        double rcov, rpoly, alpha, zeff, en, mprad, mpvcn, dkernel, qkernel;
    };
    struct Shell
    {
        int atom, ao, l, count, kind;
        double zeta, level, kcn, poly, hardness, cubic;
        double exponent[4], coefficient[4];
    };
    // One product table per pair of distinct shell types, including like types.
    static constexpr int kinds = 7; // H 1s and C/N/O 2s, 2p
    struct Product
    {
        double coupling, inverse_radius;
        double weight[16], exponent[16], center[16], variance[16];
    };
    struct Vector
    {
        double x[3];
    };
    struct Tensor
    {
        double x[6]; // xx, xy, yy, xz, yz, zz
    };

    int atoms, shells, orbitals, electrons;
    const Atom* atom;
    const Shell* shell;
    const Product* product;
    const int *ao_atom, *ao_shell, *offset; // offset[shells] = orbitals
    const double* neutral;                  // shell occupations [e]
    int* partners;                          // atoms per row including self, in cluster order
    Vector* xyz;                            // relative to atom zero [Bohr]
    double *cn, *radius, *repulsion;        // CN', AES radius [Bohr], half pair sum [Eh] per atom
    double* onsite;                         // shell levels [Eh]
    // Dense row-major AO matrices. Moments about the row atom.
    double *overlap, *h0; // dimensionless, Eh
    Vector* dipole;       // Bohr
    Tensor* quadrupole;   // traceless Buckingham form [Bohr^2]
    int* error;           // first fault since build, cleared by the caller on retry
};

class Gfn2Geometry
{
  public:
    explicit Gfn2Geometry(const BuildContext& ctx);
    ~Gfn2Geometry();
    Gfn2Geometry(const Gfn2Geometry&) = delete;
    Gfn2Geometry& operator=(const Gfn2Geometry&) = delete;

    // Frame, cell and list use the same length unit. Enqueue after NeighborList.
    void update(const LaunchContext& ctx, double angstrom_per_unit = 1.) const;
    [[nodiscard]] Gfn2Data data() const { return data_; }

  private:
    struct Storage;
    std::unique_ptr<Storage> storage_;
    Gfn2Data data_{};
};
} // namespace ATV::cuda::semiempirical::internal
