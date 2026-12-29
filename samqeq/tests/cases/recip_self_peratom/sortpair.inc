# one leg of the sort-on / sort-off pair. Caller sets ${nev} (fix nevery), ${srt} (atom_modify
# sort args) and ${out} (per-step pe file). 64 rigid SPC-FQ waters, `recip_self peratom`, a reneighbor EVERY step (check
# no), 20 NVE steps. c_i is force-free, so both legs follow the same trajectory to round-off; atom sorting only permutes
# the LOCAL order, so with a correct per-atom self term both legs report the same pe at every step.
units           metal
atom_style      full
boundary        p p p
atom_modify     sort ${srt}
lattice         sc 3.1
region          box block 0 4 0 4 0 4
create_box      2 box
mass            1 15.9994
mass            2 1.008
molecule        h2o spcfq.mol
create_atoms    0 box mol h2o 12345
group           fq type 1 2
set             type 1 charge -0.85
set             type 2 charge  0.425
pair_style      hybrid/overlay lj/cut 10.0 coul/long 10.0 coul/shield/intra 5.0 all
pair_coeff      1 1 lj/cut 0.01275 3.176
pair_coeff      1 2 lj/cut 0.0 1.0
pair_coeff      2 2 lj/cut 0.0 1.0
pair_coeff      * * coul/long
pair_coeff      * * coul/shield/intra 1.11
kspace_style    pppm/samqeq 1.0e-6
kspace_modify   mesh 12 12 12 gewald 0.30
neighbor        2.0 bin
neigh_modify    every 1 delay 0 check no
velocity        all create 600 12345 mom yes rot yes
fix             chg fq qeq/sam ${nev} 0.0 10.0 1.0e-10 spcfq_expt.param
fix_modify      chg recip_self peratom
fix             integ all rigid/nve/small molecule
timestep        0.0005
thermo          1
thermo_style    custom step pe
thermo_modify   format float %.12g
variable        pe_now equal pe
fix             rec all print 1 "${pe_now}" file ${out} screen no
run             20
