# shared body: Au(111) 5L | benzene (3.3 A, fcc hollow; 240 Au mol 0 + 12 benzene atoms mol 1,
# data.aub_m0_z3p3) on the gas route: lr_ewald 0, pair zero, `shield gaussian` (so the
# default `etaloc kernel match` is the Gaussian solve kernel), gself on width 0.50 on type 1 (Au) only, cap 64, floor 0.6.
# The decks set (index defaults below):
#   ENVSELF none (no keyword) | gas | solve GSELF 1 | 0 HOP 9 | 3 (param file au_h9 / au_h3)
#   ENVDIAG none | bare | quartic | scr NRUN 1 | 2 TAG (names etaloc.<TAG>.dump)
variable        ENVSELF index none
variable        GSELF index 1
variable        HOP index 9
variable        ENVDIAG index none
variable        NRUN index 1
variable        TAG index probe
units           metal
atom_style      full
boundary        p p f
read_data       data.aub_m0_z3p3
pair_style      zero 14.0
pair_coeff      * *
neighbor        2.0 bin
neigh_modify    every 1 delay 0 check no
group           sub type 1
group           benz type 2 3
fix             beq all qeq/sam 1 0.0 10.0 1.0e-8 au_h${HOP}.param maxiter 20000
fix_modify      beq shield gaussian
if "${GSELF} == 1" then "fix_modify beq gself on width 0.50 types 1"
if "${ENVDIAG} != none" then "fix_modify beq etaloc envdiag ${ENVDIAG}"
if "${ENVSELF} != none" then "fix_modify beq etaloc envself ${ENVSELF}"
compute         cq all property/atom q
compute         qb benz reduce sum c_cq
compute         qGx sub reduce max c_cq
compute         qGn sub reduce min c_cq
thermo_style    custom step c_qb f_beq c_qGx c_qGn
thermo          1
run             0
if "${NRUN} == 2" then "run 0"
write_dump      all custom etaloc.${TAG}.dump id type x y z q f_beq modify sort id format line "%d %d %.6f %.6f %.6f %.12g %.12g"
write_dump      all custom charges.dump id q modify sort id format line "%d %.17g"
print           "RESULT tag=${TAG} Q_benzene=$(c_qb:%.10g) qS_max=$(c_qGx:%.6g) qS_min=$(c_qGn:%.6g)"
