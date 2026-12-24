#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Negative controls for jit_validate.py: break one thing at a time (15 kinds) in a copy of a VALID cold-start audit run and
# check that the validator says INVALID for every broken copy and VALID for the unmodified copy (measurement only; works on
# copies in a temp dir, removed at the end).
# usage: jit_negctl.sh <run dir> <client results dir> <label> [tp=8]
#   READY_PATTERN (env, default "fired up") = the text of the engine's ready log line, passed to jit_validate.py.
#   <run dir> holds summary.json, summary.md, phases.txt, events_after_up.tsv, analyze.log, [build.txt], srv_*.log[.gz]
#   and the probe logs as probe/ or probe_logs.tgz.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$1; RES=$2; L=$3; TP=${4:-8}; RP=${READY_PATTERN:-fired up}
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT; mkdir -p "$W/base/probe" "$W/res"
if [ -f "$SRC/probe_logs.tgz" ]; then tar xzf "$SRC/probe_logs.tgz" -C "$W/base"; else cp "$SRC"/probe/*.log "$W/base/probe/"; fi
for f in summary.json summary.md phases.txt events_after_up.tsv build.txt analyze.log; do [ -f "$SRC/$f" ] && cp "$SRC/$f" "$W/base/"; done
cp "$SRC"/srv_*.log* "$W/base/"
for f in "$RES"/${L}_*.json; do cp "$f" "$W/res/"; done
UP=$(awk '$1=="up"{print $2}' "$W/base/phases.txt")
PIDS=($(grep -l -P "\tCTX\t" "$W"/base/probe/cupti.*.log | sed 's/.*cupti\.\([0-9]*\)\.log/\1/'))
NP=${#PIDS[@]}; PA=${PIDS[$((1 % NP))]}; PB=${PIDS[$((NP - 1))]}; PC=${PIDS[0]}
srvtxt() { f=$(ls "$W"/base/srv_*.log* | head -1); case $f in *.gz) zcat "$f" ;; *) cat "$f" ;; esac; }
mk() { rm -rf "$W/c" "$W/cres"; cp -r "$W/base" "$W/c"; cp -r "$W/res" "$W/cres"; }
vrun() { python3 -I "$HERE/jit_validate.py" --out "$W/c" --label "$L" --results "$W/cres" --probe "$W/c/probe" --tp "$TP" --ready-pattern "$RP" > "$W/o.txt" 2>&1; rc=$?; }
# keep: a copy that is not broken must still read VALID (guards against a check that invalidates real runs)
keep() {
  local name=$1
  vrun
  if [ $rc = 0 ]; then echo "NC $name: VALID (as it must be)"; else echo "NC $name: false INVALID  <-- $(grep -m2 '^FAIL' "$W/o.txt" | cut -c1-150 | tr '\n' ' ')"; fi
}

run() {
  local name=$1
  vrun
  if [ $rc = 0 ]; then case $name in 0*) echo "NC $name: VALID (as it must be)" ;; *) echo "NC $name: VALID  <-- NOT CAUGHT" ;; esac; else echo "NC $name: caught ($(grep -m2 '^FAIL' "$W/o.txt" | cut -c1-150 | tr '\n' ' '))"; fi
}
mk; run "0 unchanged copy"; [ $rc = 0 ] || echo "   baseline is INVALID: fix the run first"
mk; rm "$W/c/probe/cupti.${PA}.log"; run "1 one TP rank's CUPTI log missing"
mk; awk -v up="$UP" 'BEGIN{u=up*1e9} $1+0 < u' "$W/base/probe/cupti.${PB}.log" > "$W/c/probe/cupti.${PB}.log"; run "2 one rank's probe died before up"
mk; grep -v "^client_end $(awk '$1=="client_start"{print $2}' "$W/base/phases.txt" | tail -1)" "$W/base/phases.txt" > "$W/c/phases.txt"; run "3 last client segment never ended"
mk; grep -v '^up ' "$W/base/phases.txt" > "$W/c/phases.txt"; run "4 no up stamp"
mk; f=$(ls "$W"/cres/*.json | head -1); python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
r = d['records'] if 'records' in d else d['reps'][0]['records']
r[0]['n_out'] = 0
json.dump(d, open(sys.argv[1], 'w'))" "$f"; run "5 a request without output"
mk; t=$(srvtxt); rm "$W"/c/srv_*.log*; { echo "$t"; echo "Traceback (most recent call last):"; } > "$W/c/srv_x.log"; run "6 Traceback in the only engine log"
mk; rm "$(ls "$W"/cres/*.json | tail -1)"; run "7 one segment's client JSON missing"
mk; grep -v '"mod": "triton.runtime.jit"' "$W/base/probe/py.${PC}.log" > "$W/c/probe/py.${PC}.log"; run "8 one rank without the Triton hook"
mk; head -n -1 "$W/base/analyze.log" > "$W/c/analyze.log"; run "9 analyze did not finish"
mk; t=$(srvtxt); rm "$W"/c/srv_*.log*; echo "$t" | grep -v -F "$RP" > "$W/c/srv_x.log"; run "10 the only engine log never logged ready"
mk; rm "$W/c/events_after_up.tsv"; run "11 no event table"
mk; printf '0\t%s\t0\tERR\tsubscribe\t0\tcuptiSubscribe=1\n' "$PA" >> "$W/c/probe/cupti.${PA}.log"; run "12 CUPTI probe init error (ERR row) in one rank's log"
# controls 6 and 10 rewrite the run's engine logs into one file, so they cannot see a rank the validator never
# opened. Keep a two-log form as the regression net for that.
mk; t=$(srvtxt); rm "$W"/c/srv_*.log*; echo "$t" > "$W"/c/srv_a.log; { echo "$t"; echo "Traceback (most recent call last):"; } >> "$W"/c/srv_z.log; run "13 Traceback in a rank log other than the first"
mk; t=$(srvtxt); rm "$W"/c/srv_*.log*; echo "$t" | grep -v -F "$RP" > "$W"/c/srv_a.log; echo "$t" > "$W"/c/srv_z.log; keep "14 ready line only in a rank log other than the first"
mk; t=$(srvtxt); rm "$W"/c/srv_*.log*; echo "$t" | grep -v -F "$RP" > "$W"/c/srv_a.log; echo "$t" | grep -v -F "$RP" > "$W"/c/srv_z.log; run "15 no rank log reported ready"
rm -rf "$W"
