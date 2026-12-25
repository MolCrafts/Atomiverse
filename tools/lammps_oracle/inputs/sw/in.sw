clear
units metal
atom_style atomic
newton on
region cell prism 0 {x} 0 {y} 0 {z} {xy} {xz} {yz}
create_box {types} cell
{atoms}
mass * 1
pair_style sw threebody {mode}
pair_coeff * * {potential} {mapping}
compute pv all pressure NULL virial
thermo_style custom step pe vol c_pv[1] c_pv[2] c_pv[3] c_pv[4] c_pv[5] c_pv[6]
thermo_modify norm no
run 0 post no
