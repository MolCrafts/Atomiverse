clear
units lj
atom_style full
boundary p p p
region box block 0 12 0 12 0 12
create_box 1 box dihedral/types 3 extra/dihedral/per/atom 1 extra/special/per/atom 4
create_atoms 1 single 4 4 4
create_atoms 1 single 5.125 4.5 4.375
create_atoms 1 single 5.75 5.625 5.25
create_atoms 1 single 6.25 6.25 6.125
create_atoms 1 single 2 8 2
create_atoms 1 single 3 8.5 2.125
create_atoms 1 single 3.5 9.125 3.25
create_atoms 1 single 4.5 9.5 2.75
create_atoms 1 single 7 2 7
create_atoms 1 single 8 2.5 7.125
create_atoms 1 single 8.5 3.125 8.25
create_atoms 1 single 9.5 3.5 7.75
mass 1 1
pair_style zero 2.5
pair_coeff * *
comm_modify cutoff 5
dihedral_style multi/harmonic
dihedral_coeff 1 0.5 -1.3 0.8 0.4 -0.2
dihedral_coeff 2 -0.7 0.2 -0.6 1.1 0.3
dihedral_coeff 3 0 0 0 0 0
create_bonds single/dihedral 1 1 2 3 4
create_bonds single/dihedral 2 5 6 7 8
create_bonds single/dihedral 3 9 10 11 12
compute pv all pressure NULL virial
thermo_style custom step pe vol c_pv[1] c_pv[2] c_pv[3] c_pv[4] c_pv[5] c_pv[6]
thermo_modify norm no
run 0 post no
