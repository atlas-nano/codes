# shared body: the Zn deck (benzene 3.25 A above Zn + image sites,
# gself types 1 4, pppm route). Decks set GSE before including this file. Writes charges.dump for refusals.sh.
variable        PAR index zn_r1.param
variable        GSE index default
variable        TAG index t
units           metal
atom_style      full
boundary        p p f
read_data       data.r1_z03p25
pair_style      hybrid/overlay lj/cut 12.0 coul/long 12.0 coul/shield/intra 12.0 all gaussian
pair_coeff      * * lj/cut 0.0 1.0
pair_coeff      * * coul/long
pair_coeff      * * coul/shield/intra 0.5
pair_coeff      2 2 coul/shield/intra 0.759
pair_coeff      3 3 coul/shield/intra 0.371
kspace_style    pppm/samqeq 1.0e-9
kspace_modify   slab 3.0 gewald 0.35
neighbor        2.0 bin
neigh_modify    every 1 delay 0 check no
group           sub type 1 4
group           benz type 2 3
fix             beq all qeq/sam 1 0.0 10.0 1.0e-8 ${PAR} maxiter 20000
fix_modify      beq shield gaussian
fix_modify      beq recip_self peratom
fix_modify      beq gself on width 0.735 types 1 4
fix_modify      beq chilevels frontier
if "${GSE} != default" then "fix_modify beq etaloc gselfedges ${GSE}"
compute         cq all property/atom q
compute         qb benz reduce sum c_cq
thermo_style    custom step c_qb f_beq
thermo_modify   format float %22.15g
run             0
write_dump      all custom charges.dump id q modify sort id format line "%d %.17g"
