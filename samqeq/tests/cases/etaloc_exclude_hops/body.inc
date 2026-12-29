# shared body: the benzene/graphite family (3 periodic graphite sheets, all molecule 1, + benzene molecule 2;
# r_loc 12; gas route, pair zero). Decks set DATA / PAR / EXCL / BONDED / NRUN before including this file.
variable        DATA index data.bzgr_z03p25
variable        PAR index grbz_rloc12.param
variable        EXCL index default
variable        BONDED index 0
variable        NRUN index 1
units           metal
atom_style      full
boundary        p p f
read_data       ${DATA}
if "${BONDED} == 1" then "bond_style zero" "bond_coeff *" "special_bonds lj/coul 1.0e-8 1.0e-8 1.0"
pair_style      zero 14.0
pair_coeff      * *
neighbor        2.0 bin
neigh_modify    every 1 delay 0 check no
fix             beq all qeq/sam 1 0.0 10.0 1.0e-6 ${PAR} maxiter 5000
fix_modify      beq precond ilu
if "${EXCL} != default" then "fix_modify beq etaloc exclude ${EXCL}"
thermo_style    custom step pe
thermo          1
run             0
if "${NRUN} == 2" then "run 0"
write_dump      all custom charges.dump id q modify sort id format line "%d %.17g"
