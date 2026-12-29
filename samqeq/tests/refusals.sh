#!/usr/bin/env bash
# samQEq refusal tests . run_tests.sh diffs numbers and has no way to expect an error; this script does.
#
# For every cases/<name>/in.refuse_* deck:
#   - a deck with a line `# EXPECT: <string>` PASSes only if LAMMPS exits NON-zero AND <string> is in its output
#     (the refusal fired, for the stated reason);
#   - a deck with a line `# EXPECT_OK` is the positive control (the way out the refusal names): it PASSes only if
#     LAMMPS exits 0 AND writes charges.dump.
# For every cases/<name>/in.warn_* deck (-- warnings, not refusals):
#   - `# EXPECT_WARN: <string>` PASSes only if LAMMPS exits 0, writes charges.dump AND prints `WARNING: <string>`;
#   - `# EXPECT_NOWARN: <string>` is the negative control: same, but that warning must be ABSENT. Repeatable:
#     every EXPECT_NOWARN line is checked (before, only the first was).
#   (`WARNING: ` is prepended to the grep so the deck's own comment line can never satisfy it.)
#   (both optional, warn decks only): `# EXPECT_WARN_COUNT: <n>` -- the EXPECT_WARN line must appear exactly
#   n times (a once-per-run warning); `# EXPECT_LOG: <prefix>` (repeatable) -- some output line must START with <prefix>
#   (anchored at the line start, so the deck's comment echo can never satisfy it; e.g. assert the route a
#   code USED from its per-init log lines, not the configured one).
#   (optional, warn decks only, repeatable): `# EXPECT_LOG_COUNT: <n> <prefix>` -- EXACTLY n output lines start
#   with <prefix> (anchored as EXPECT_LOG; n = 0 asserts absence), e.g. one step-0 SOLVER-DIAG line, not three.
#   (optional, ANY deck kind, repeatable): `# EXPECT_LOG_RE: <ERE>` -- some output line must match the POSIX
#   extended regex (grep -E; anchor it with ^ so the deck's own comment echo cannot satisfy it). Used to pre-register the
#   numeric terms of a log line (e.g. a diagnostic's terms to ~1e-4) rather than only its prefix.
# An optional `# NP: <n>` line runs that deck on n MPI ranks (default 1: collective refusals at np > 1).
# An optional `# ARGS: <flags>` line adds LAMMPS command-line flags for that deck. `{KK}` in it expands to $KK
# (default `-k on g 1 -sf kk`, as in kk/kk.sh; a CPU-only Kokkos build passes KK="-k on t 1 -sf kk")..
#
# Usage:
#   ./refusals.sh # all probes
#   LMP=/path/to/lmp ./refusals.sh # override the LAMMPS binary
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LMP="${LMP:-$(command -v lmp || echo lmp)}"
if [ ! -x "$LMP" ]; then echo "ERROR: LAMMPS binary not found/executable: $LMP" >&2; exit 2; fi

pass=0; fail=0; mism=0; skip=0
# Build-config gating: a deck whose ARGS launch Kokkos (`{KK}`, `-k on`, `-sf kk`) needs a KOKKOS build. On a build
# without it the deck is SKIPPED with that reason (not FAILED): the probe cannot run there, and run_tests.sh likewise
# leaves out what the build cannot run. The package list is read from `lmp -h`.
PKGS=" $("$LMP" -h 2>/dev/null | awk '/^Installed packages:/{f=1; next} f && NF {printf "%s ", $0; g=1; next} g {exit}') "
for deck in "$HERE"/cases/*/in.refuse_* "$HERE"/cases/*/in.warn_*; do
  [ -f "$deck" ] || continue
  dir="$(dirname "$deck")"; name="$(basename "$dir")/$(basename "$deck")"
  expect="$(sed -n 's/^# EXPECT: //p' "$deck" | head -1)"
  ok=0; grep -q '^# EXPECT_OK' "$deck" && ok=1
  warn="$(sed -n 's/^# EXPECT_WARN: //p' "$deck" | head -1)"
  nowarn="$(sed -n 's/^# EXPECT_NOWARN: //p' "$deck" | head -1)"
  wcount="$(sed -n 's/^# EXPECT_WARN_COUNT: //p' "$deck" | head -1)"
  args="$(sed -n 's/^# ARGS: //p' "$deck" | head -1)"; args="${args//\{KK\}/${KK:--k on g 1 -sf kk}}"
  np="$(sed -n 's/^# NP: //p' "$deck" | head -1)"; np="${np:-1}"
  case " $args " in *" -k on "*|*" -sf kk "*|*" -suffix kk "*)
    case "$PKGS" in *" KOKKOS "*) ;; *) echo "SKIP $name (Kokkos probe: this build has no KOKKOS package)"; skip=$((skip+1)); continue;; esac;; esac
  if [ -z "$expect" ] && [ $ok -eq 0 ] && [ -z "$warn" ] && [ -z "$nowarn" ]; then
    echo "FAIL $name (no '# EXPECT:', '# EXPECT_OK', '# EXPECT_WARN:' or '# EXPECT_NOWARN:' line)"; fail=$((fail+1)); continue; fi
  work="$(mktemp -d)"
  cp "$dir"/* "$work"/ 2>/dev/null
  rm -f "$work/charges.dump" "$work/pe.txt" "$work/log.lammps"
  ( cd "$work" && mpirun -np "$np" "$LMP" $args -in "$(basename "$deck")" -nb > run.log 2>&1 )
  rc=$?
  # a Kokkos launch-form mismatch (GPU form on a CPU-only Kokkos build, or the reverse, or no visible GPU)
  # aborts at device init, before the probe runs -- report it as that, not as a missing message/warning.
  if [ -n "$args" ] && [ $rc -ne 0 ] && grep -qE "GPUs are requested but Kokkos has not been compiled|Kokkos has been compiled with GPU-enabled backend but no GPUs are requested|Multiple CPU threads are requested but Kokkos|no CUDA-capable device|cudaErrorNoDevice" "$work/run.log"; then
    case " $args " in *" t "*) alt="-k on g 1 -sf kk (GPU Kokkos build)";; *) alt="-k on t 1 -sf kk (CPU-only Kokkos build)";; esac
    echo "FAIL $name (KK FORM MISMATCH: the Kokkos launch form '$args' does not fit this build/node -- try KK='$alt'; the probe itself did not run)"
    fail=$((fail+1)); mism=$((mism+1)); rm -rf "$work"; continue
  fi
  # EXPECT_LOG_RE lines (any deck kind); a non-empty list = the regexes no output line matched
  remiss="$(sed -n 's/^# EXPECT_LOG_RE: //p' "$deck" | while IFS= read -r re; do grep -qE -- "$re" "$work/run.log" || echo "$re"; done)"
  if [ -n "$remiss" ]; then
    echo "FAIL $name (rc $rc; expected log regex(es) unmatched:)"; printf '%s\n' "$remiss" | sed 's/^/    /'
    grep -m3 -E "ERROR" "$work/run.log" | cut -c1-400 | sed 's/^/    got: /'
    fail=$((fail+1)); rm -rf "$work"; continue
  fi
  if [ -n "$warn" ] || [ -n "$nowarn" ]; then
    if [ $rc -ne 0 ] || [ ! -s "$work/charges.dump" ]; then
      echo "FAIL $name (warning probe must run; rc $rc; tail of run.log:)"; tail -3 "$work/run.log" | sed 's/^/    /'; fail=$((fail+1))
    elif [ -n "$warn" ] && ! grep -qF -- "WARNING: $warn" "$work/run.log"; then echo "FAIL $name (expected warning missing)"; fail=$((fail+1))
    elif fired="$(sed -n 's/^# EXPECT_NOWARN: //p' "$deck" | while IFS= read -r nw; do
                   grep -qF -- "WARNING: $nw" "$work/run.log" && echo "$nw"; done)"
         [ -n "$fired" ]; then
      echo "FAIL $name (warning(s) fired but must be silent:)"; printf '%s\n' "$fired" | sed 's/^/    /'; fail=$((fail+1))
    elif [ -n "$wcount" ] && [ "$(grep -cF -- "WARNING: $warn" "$work/run.log")" != "$wcount" ]; then
      echo "FAIL $name (expected warning $wcount time(s), found $(grep -cF -- "WARNING: $warn" "$work/run.log"))"; fail=$((fail+1))
    elif missing="$(sed -n 's/^# EXPECT_LOG: //p' "$deck" | while IFS= read -r pre; do
                     awk -v p="$pre" 'index($0, p) == 1 { f = 1 } END { exit !f }' "$work/run.log" || echo "$pre"; done)"
         [ -n "$missing" ]; then
      echo "FAIL $name (expected log line(s) missing, anchored at line start:)"; printf '%s\n' "$missing" | sed 's/^/    /'; fail=$((fail+1))
    elif badc="$(sed -n 's/^# EXPECT_LOG_COUNT: //p' "$deck" | while IFS= read -r spec; do
                  n="${spec%% *}"; pre="${spec#* }"
                  c="$(awk -v p="$pre" 'index($0, p) == 1 { c++ } END { print c+0 }' "$work/run.log")"
                  [ "$c" = "$n" ] || echo "$pre (expected $n, found $c)"; done)"
         [ -n "$badc" ]; then
      echo "FAIL $name (log line count(s) wrong, anchored at line start:)"; printf '%s\n' "$badc" | sed 's/^/    /'; fail=$((fail+1))
    else echo "PASS $name (runs; warning ${warn:+present}${nowarn:+absent} as expected)"; pass=$((pass+1)); fi
  elif [ $ok -eq 1 ]; then
    if [ $rc -eq 0 ] && [ -s "$work/charges.dump" ]; then echo "PASS $name (runs: rc 0, charges.dump written)"; pass=$((pass+1))
    else echo "FAIL $name (control must run; rc $rc; tail of run.log:)"; tail -3 "$work/run.log" | sed 's/^/    /'; fail=$((fail+1)); fi
  else
    if [ $rc -ne 0 ] && grep -qF -- "$expect" "$work/run.log"; then echo "PASS $name (refused: rc $rc, message found)"; pass=$((pass+1))
    elif [ $rc -eq 0 ]; then echo "FAIL $name (NOT refused: LAMMPS exited 0)"; fail=$((fail+1))
    else echo "FAIL $name (rc $rc but expected message missing; tail of run.log:)"; tail -3 "$work/run.log" | sed 's/^/    /'; fail=$((fail+1)); fi
  fi
  rm -rf "$work"
done
echo "-----"
echo "refusals passed=$pass failed=$fail skipped=$skip${mism:+$( [ $mism -gt 0 ] && echo " (kk-form mismatches=$mism: set KK)")}"
[ $fail -eq 0 ]
