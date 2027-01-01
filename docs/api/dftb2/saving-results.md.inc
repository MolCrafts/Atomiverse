## Saving results and changing controls

Save the values you need before changing settings or evaluating again.
In Python, `saved = method.last_cm5_charges()` keeps an independent,
writable `float64` array of shape `(N,)`. The same holds for
`last_charges()`. In C++, copy the elements of each span into a vector.
The spans borrow the method's storage.

For both clusters and lattices, changing the SCC tolerance, iteration
cap, mixing fraction, predictor order, spin parameters, Hubbard U,
shell resolution, on-site integrals, electric field, Ewald settings or
k-point mesh clears all previous results. This includes changing
time-reversal symmetry on the mesh. Reapplying the same on-site integrals
in any row order preserves the results. Calling `set_dispersion` or
`set_solvation` clears results even if the parameters are unchanged.

After a control change or a failed evaluation, the method reports the
same state as before its first solve. This includes failures while
`Evaluate` builds the plan or imports the Frame, such as a missing
neighbor list or an unknown unit style. In Python, passing `None` to
`calc_energy`, `calc_forces` or `calc_stress` raises `TypeError` and clears
the results. `Evaluate.run(None)` also clears the results and raises an
exception. Its type depends on the mounted components. For example, with
an `EwaldGroupGroup` observer, preparing the Frame can raise `AttributeError`.
`last_energy()` returns NaN, both charge arrays are empty and
`last_scc_iterations()` returns zero. Run the calculation again before
reading new results. For example, after `method.set_max_iter(88)` on the
water molecule above, call `method.calc_energy(frame)` again.
