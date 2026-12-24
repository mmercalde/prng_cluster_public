#!/bin/bash
# localhost_s691a.sh SCRIPT : the reader's localhost branch, with `bash` replaced by a stub that prints the reply. Synthetic data.
set -e
eval "$(awk '/^_ramdisk_recheck_node\(\) \{/{p=1} p{print} p&&/^}/{exit}' "$1")"
_ramdisk_recheck_probe() { :; }
A=$(printf train | sha256sum | cut -c1-64); B=$(printf holdout | sha256sum | cut -c1-64)
declare -A _RC_WANT=([t]=$A [h]=$B)
bash() { printf "$REPLY_TEXT"; return "$RC"; }
try() { REPLY_TEXT=$2 RC=$3; x=$(_ramdisk_recheck_node localhost /d t h); echo "$1 | ${x:-pass}" | tr '\n' ';' | cut -c1-200; echo; }
G="S109F_READY\nS109F_SHA $A t\nS109F_SHA $B h\nS109F_END"
try "right, final line end" "$G\n" 0; try "right, no final line end" "$G" 0; try "right, exit 7" "$G\n" 7
try "cut after 30 right" "S109F_READY\nS109F_SHA ${A:0:30}" 7; try "30 right then line end" "S109F_READY\nS109F_SHA ${A:0:30}\n" 7
try "space for char 1" "S109F_READY\nS109F_SHA  ${A:1} t\nS109F_SHA $B h\nS109F_END\n" 0
