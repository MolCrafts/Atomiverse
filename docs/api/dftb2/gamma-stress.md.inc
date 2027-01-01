To evaluate the same cell at Γ only, continue with the same frame and method.

```python
d.set_k_points(atv.semiempirical.MonkhorstPack())
xx, yy, zz, xy, xz, yz = d.calc_stress(frame)
sigma = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
print(d.last_energy(), sigma)
```

Expect about −888.059399 eV and xy ≈ 0.000126 eV/Å³. A simple shear
that adds h times y to x in both the cell and atomic positions gives
xy = −(dE/dh)/V at h = 0. Changing y by h times x at the same time
would measure twice that value. This convention also applies to molecular
virials and the optional D3 correction.
