# Offline DFTB+ pin — H₂O / mio-1-1 / SCC-DFTB2

```text
oracle: dftb+
oracle_version: 24.1
```

## Geometry

Same as `reg_h2o_dftb2_mio` / `reg_dftb3-water-mio` (Å):

| Atom | x | y | z |
| ---- | - | - | - |
| O | 0 | 0 | 0 |
| H | 0.96 | 0 | 0 |
| H | −0.24 | 0.93 | 0 |

## Pin (re-run 2026-07-29 on this host)

| Quantity | Value |
| -------- | ----- |
| Total energy | **−4.0776668457 Ha = −110.9590 eV** |

```bash
source tools/tb_oracle/setup_dftbplus_env.sh
tools/tb_oracle/run_dftbplus_pin.sh tools/tb_oracle/inputs/dftbplus/h2o_mio_scc mio
```

The archived static gate uses −110.9589675208 eV with an absolute
tolerance of 1e-4 eV. The molecular dynamics deck in
`../h2o_mio_bomd/` reuses this geometry. See
`regressions/semiempirical/dftb2/REFERENCE.md` for the replay.
