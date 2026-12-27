# Multi-k SCC-DFTB2 inputs for DFTB+ 26.1

Use `polar.hsd` with `../dftb2-ewald-gamma/geo.gen` and mio-1-1.
The [reference record](../../../../../regressions/semiempirical/dftb2/REFERENCE.md#polar-multi-k-scc-dftb2)
gives the offline command. The driver fills the SK prefix, runs the explicit
mesh and generates the weight and shear controls.

The local `geo.gen` and `dftb_in.hsd` form an optional carbon chain example.
Replace `PLACEHOLDER_SK_DIR` with the mio-1-1 directory. Its four points are
the even Monkhorst–Pack mesh. The polar deck supplies the acceptance data.
