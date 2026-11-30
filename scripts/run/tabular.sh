#!/usr/bin/env bash
# exploratory-study-0 (Phase 0): exact tabular pipeline and controls (CPU). Usage: scripts/run/tabular.sh EXPERIMENT
#   debug          every condition, 2 seeds, short optimisation (minutes)
#   debug_learned  same, reward and termination learned from data
#   controls       oracle / fixed / learned over N (learned reward and termination)
# Each runs the sweep (resumable), then analyze + plot -> results/analysis/exploratory-study-0/<exp>/
source "$(dirname "$0")/_common.sh"
case ${1:-} in
  debug|debug_learned|controls)
    sweep "configs/exploratory-study-0/$1.yaml" cpu
    py scripts/tabular_report.py analyze "configs/exploratory-study-0/$1.yaml"
    py scripts/tabular_report.py plot "configs/exploratory-study-0/$1.yaml" ;;
  *) usage ;;
esac
