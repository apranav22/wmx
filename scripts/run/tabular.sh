#!/usr/bin/env bash
# Phase 0: exact tabular pipeline and controls (CPU). Usage: scripts/run/tabular.sh EXPERIMENT
#   debug     every condition, 2 seeds, short optimisation (minutes)
#   controls  oracle / fixed / learned over N
# Each runs the sweep (resumable), then analyze + plot -> results/analysis/tabular/<exp>/
source "$(dirname "$0")/_common.sh"
case ${1:-} in
  debug|controls)
    sweep "configs/tabular/$1.yaml" cpu
    py scripts/tabular_report.py analyze "configs/tabular/$1.yaml"
    py scripts/tabular_report.py plot "configs/tabular/$1.yaml" ;;
  *) usage ;;
esac
