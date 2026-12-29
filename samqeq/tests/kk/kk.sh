#!/usr/bin/env bash
# tests/kk/kk.sh — the Kokkos/GPU arm of the samQEq regression suite .
#
# Runs cases/<name>/in.lammps with `-k on g 1 -sf kk` at np 1 and compares to the HOST goldens. The host
# runner (run_tests.sh) never sees a device path, which is why the second-run rho1d defect lived in every
# kk production run and 3 suite cases without a single suite failure.
#
# Expectations live in kk/expect.txt, one line per case: <case> PASS <rtol> | REFUSED <error-substring> | XFAIL <why>
#   PASS ran, charges (and pe.txt) match the host golden within <rtol> [and optional <atol>; default ATOL 1e-12]
#           [: plus, if cases/<name>/kk_warn.txt exists, a `WARNING:` line containing its first line]
#           [: plus, if cases/<name>/kk_log.txt exists, every non-empty, non-# line of it must appear verbatim
#            somewhere in log.lammps -- e.g. "host csr matvec ran 0 times" (no host CSR consumer after the setup
#            self-checks); a line `COUNT>=k <substring>` needs at least k matches, e.g. `COUNT>=3 samqeq SOLVER-DIAG
#            step 0: CG` (the device CG publishes the host-format DIAG line; the self-check prints none);
#            a line `NOT <substring>` FAILS the case if the substring appears anywhere in log.lammps]
#   REFUSED LAMMPS must stop with an ERROR line containing <substring> (refused-by-design on kk: slab, peratom,
#           atom_style charge) — a case that unexpectedly RUNS is a FAIL (a refusal silently lifted)
#   XFAIL known device discrepancy/crash (frontier-gate cases) — reported, not counted as pass;
#           a case that unexpectedly PASSES is reported loudly so the expectation gets retired
# Cases absent from expect.txt are FAIL "unclassified" — every suite case must be classified for the device arm.
#
# REF=golden (default) compares with the local host goldens (cases/<name>/golden/). REF=host runs the
# SAME binary on the host path first (no $KK flags) and compares kk with that run instead — the cluster mode: a
# cluster binary's host result differs from the local goldens by cross-machine noise (2.5e-3 on one case), which
# under REF=golden shows up as a kk FAIL that the device did not cause. REF=host also prints the host-vs-golden
# deviation as an info line (never counted), and a host run that fails is a FAIL "no host reference", never a PASS.
#
# KK_LAUNCH: launcher prefix for every LAMMPS call (e.g. `srun -n 1 --gpus 1`), so the kk arm runs inside the
# same allocation as the rest of the suite rather than bare on a login node.
#
# Exit: 0 all as expected; 1 a case failed; 3 SKIPPED (no Kokkos styles in the binary, or no usable GPU) —
# distinct from 0 on purpose: a CI that treats "no GPU" as green is how this went unseen.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; T="$HERE/.."
LMP="${LMP:-$(command -v lmp || echo lmp)}"
KL="${KK_LAUNCH:-}"   # cluster: e.g. "srun --jobid=J -n 1 -c 32 --gpus-per-task=1"; empty = bare (local)
KK="${KK:--k on g 1 -sf kk}"; ATOL="${ATOL:-1e-12}"; EXPECT="${EXPECT:-$HERE/expect.txt}"
REF="${REF:-golden}"; case "$REF" in golden|host) ;; *) echo "kk.sh: REF must be golden or host, got '$REF'"; exit 2 ;; esac

# ---- preflight: say loudly why nothing ran, and exit 3, never 0 ------------------------------------------
[ -x "$LMP" ] || { echo "SKIP kk arm: no binary at $LMP"; exit 3; }
$KL "$LMP" -h 2>/dev/null | grep -q "qeq/sam/kk" || { echo "SKIP kk arm: $LMP has no qeq/sam/kk style (built without KOKKOS+SAMQEQ)"; exit 3; }
pf="$(mktemp -d)"; printf 'print "kk-preflight-ok"\n' > "$pf/in.pf"
if ! ( cd "$pf" && timeout 120 $KL "$LMP" $KK -in in.pf -log none -screen screen.txt >/dev/null 2>&1 && grep -q kk-preflight-ok screen.txt ); then
  echo "SKIP kk arm: '$LMP $KK' cannot start (no GPU / Kokkos device init failed):"; tail -3 "$pf/screen.txt" | sed 's/^/    /'; rm -rf "$pf"; exit 3; fi
rm -rf "$pf"

CASES=("$@"); [ ${#CASES[@]} -eq 0 ] && while IFS= read -r d; do CASES+=("$d"); done < <(cd "$T/cases" && for x in */; do echo "${x%/}"; done)
pass=0; fail=0; refused=0; xfail=0; xpass=0
for c in "${CASES[@]}"; do
  dir="$T/cases/$c"; [ -f "$dir/in.lammps" ] || { echo "SKIP $c (no in.lammps)"; continue; }
  exp="$(awk -v c="$c" '$1==c {print; exit}' "$EXPECT")"; kind="$(echo "$exp" | awk '{print $2}')"; arg="$(echo "$exp" | cut -d' ' -f3- )"
  [ -z "$kind" ] && { echo "FAIL $c (unclassified in $EXPECT)"; fail=$((fail+1)); continue; }
  w="$(mktemp -d)"; cp "$dir"/* "$w"/ 2>/dev/null; rm -f "$w/charges.dump" "$w/pe.txt" "$w/log.lammps"
  ( cd "$w" && timeout 600 $KL "$LMP" $KK -in in.lammps -log log.lammps -screen none > run.log 2>&1 ); rc=$?
  err="$(grep -m1 '^ERROR' "$w/log.lammps" 2>/dev/null | cut -c1-160)"
  case "$kind" in
    REFUSED) if [ $rc -ne 0 ] && [[ "$err" == *"$arg"* ]]; then echo "REFUSED $c (as expected)"; refused=$((refused+1));
             else echo "FAIL $c (expected refusal '$arg'; rc=$rc; ${err:-no ERROR line})"; fail=$((fail+1)); fi ;;
    PASS|XFAIL)
      ref="$dir/golden"; hres=""
      if [ "$REF" = host ]; then   # the same binary, host path: the reference this device run must reproduce
        ref="$(mktemp -d)"; cp "$dir"/* "$ref"/ 2>/dev/null; rm -f "$ref/charges.dump" "$ref/pe.txt" "$ref/log.lammps"
        ( cd "$ref" && timeout 600 $KL "$LMP" -in in.lammps -log log.lammps -screen none > run.log 2>&1 ); hrc=$?
        if [ $hrc -ne 0 ] || [ ! -f "$ref/charges.dump" ]; then
          hres="no host reference: host rc=$hrc $(grep -m1 '^ERROR' "$ref/log.lammps" 2>/dev/null | cut -c1-120)"
        else hres="$(python3 "$T/lib/numdiff.py" "$dir/golden/charges.dump" "$ref/charges.dump" 1e-9 "$ATOL" 2>&1 | head -1)"; fi
      fi
      if [ "$REF" = host ] && [[ "$hres" == "no host reference"* ]]; then res="$hres"; ok=1; kind_eff=HOSTFAIL
      elif [ $rc -ne 0 ] || [ ! -f "$w/charges.dump" ]; then res="rc=$rc ${err:-$(tail -1 "$w/run.log" | cut -c1-120)}"; ok=1
      else rtol=1e-9; atol="$ATOL"
           # `PASS <rtol> [<atol>]` -- an explicit atol for cases whose device result is only tolerance-accurate
           # (gated Ewald: host BiCGStab on a non-bit-reproducible device reciprocal)
           [ "$kind" = PASS ] && { read -r rtol a2 _ <<<"$arg"; [ -n "${a2:-}" ] && atol="$a2"; }
           res="$(python3 "$T/lib/numdiff.py" "$ref/charges.dump" "$w/charges.dump" "$rtol" "$atol")"; ok=$?
           if [ $ok -eq 0 ] && [ -f "$dir/golden/pe.txt" ]; then pe="$(python3 "$T/lib/numdiff.py" "$ref/pe.txt" "$w/pe.txt" "$rtol" "$atol")" || { ok=1; res="pe.txt: $pe"; }; fi; fi
      [ "$REF" = host ] && [ -n "$hres" ] && [[ "$hres" != "no host reference"* ]] && echo "  info $c host-vs-golden: $hres"
      [ "$REF" = host ] && rm -rf "$ref"
      if [ "${kind_eff:-}" = HOSTFAIL ]; then echo "FAIL $c  ($res)"; fail=$((fail+1)); kind_eff=""; rm -rf "$w"; continue; fi
      # (a): optional cases/<c>/kk_warn.txt -- a PASS also needs a `WARNING:` line containing that text
      if [ "$kind" = PASS ] && [ $ok -eq 0 ] && [ -f "$dir/kk_warn.txt" ]; then
        kw="$(head -1 "$dir/kk_warn.txt")"
        grep '^WARNING' "$w/log.lammps" 2>/dev/null | grep -qF -- "$kw" || { ok=1; res="missing WARNING '$kw'"; }; fi
      # optional cases/<c>/kk_log.txt -- a PASS also needs every listed line (verbatim substring) in log.lammps;
      # `COUNT>=k <substring>` needs at least k matching lines (before the self-check's HOST qeq_cg printed one
      # step-0 SOLVER-DIAG line in every kk log, so only a count proved the DEVICE CG printed its own; it prints none now)
      if [ "$kind" = PASS ] && [ $ok -eq 0 ] && [ -f "$dir/kk_log.txt" ]; then
        while IFS= read -r kl; do
          [ -z "$kl" ] && continue; case "$kl" in \#*) continue;; esac
          if [[ "$kl" == NOT\ * ]]; then   # `NOT <substring>` -- the substring must appear NOWHERE in log.lammps
            ks="${kl#NOT }"
            ! grep -qF -- "$ks" "$w/log.lammps" 2>/dev/null || { ok=1; res="forbidden log line '$ks' present"; break; }
          elif [[ "$kl" == COUNT\>=* ]]; then
            kn="${kl#COUNT>=}"; kn="${kn%% *}"; ks="${kl#COUNT>=$kn }"
            kc="$(grep -cF -- "$ks" "$w/log.lammps" 2>/dev/null || true)"
            [ "${kc:-0}" -ge "$kn" ] || { ok=1; res="log line '$ks' seen ${kc:-0}x, need >= $kn"; break; }
          else
            grep -qF -- "$kl" "$w/log.lammps" 2>/dev/null || { ok=1; res="missing log line '$kl'"; break; }
          fi
        done < "$dir/kk_log.txt"; fi
      if [ "$kind" = PASS ]; then
        if [ $ok -eq 0 ]; then echo "PASS $c  ($res)"; pass=$((pass+1)); else echo "FAIL $c  ($res)"; fail=$((fail+1)); fi
      else
        if [ $ok -eq 0 ]; then echo "XPASS $c  (expected to fail: $arg -- retire the XFAIL)"; xpass=$((xpass+1)); else echo "XFAIL $c  ($arg; $res)"; xfail=$((xfail+1)); fi
      fi ;;
    *) echo "FAIL $c (bad expectation kind '$kind')"; fail=$((fail+1)) ;;
  esac
  rm -rf "$w"
done
echo "-----"; echo "kk arm (REF=$REF): passed=$pass refused-as-expected=$refused xfail=$xfail xpass=$xpass failed=$fail"
[ "$fail" -eq 0 ]
