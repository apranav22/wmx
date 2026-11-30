#!/usr/bin/env bash
# Study E1-E6: exact tabular experiments (CPU). Usage: scripts/run/study.sh EXPERIMENT [debug]
#   e1  exploitation reproduction        (sweep e1)
#   e2  mechanism: coverage + injection  (sweeps e2_coverage, e2_inject)
#   e3  dataset-size scaling             (sweep e3)
#   e4  effective horizon and bounds     (sweep e4, then Part A re-evaluation)
#   e5  functional laws: NO new runs; analyses e1 + e3 + e4 (run those first)
#   e6  environment family + optimizers  (sweeps e6, e6_opt)
#   all e1 e2 e3 e4 e5 e6
# With `debug`, the *_debug sweeps run instead (e2_inject has no debug variant). Each step is resumable; figures go to
# results/analysis/study/<exp>/. WORKERS=K limits parallel runs.
source "$(dirname "$0")/_common.sh"
s=; [[ ${2:-} == debug ]] && s=_debug
cfg() { local f="configs/study/$1$s.yaml"; [[ -f $f ]] || f="configs/study/$1.yaml"; echo "$f"; }
case ${1:-} in
  e1|e3) sweep "$(cfg "$1")" cpu; py scripts/study.py analyze "$1" "$(cfg "$1")"; py scripts/study.py plot "$1" ;;
  e2) sweep "$(cfg e2_coverage)" cpu; sweep "$(cfg e2_inject)" cpu
      py scripts/study.py analyze e2 "$(cfg e2_coverage)" "$(cfg e2_inject)"; py scripts/study.py plot e2 ;;
  e4) sweep "$(cfg e4)" cpu; py scripts/study.py analyze e4 "$(cfg e4)"; py scripts/study.py reeval "$(cfg e4)"
      py scripts/study.py plot e4 ;;
  e5) py scripts/study.py analyze e5 "$(cfg e1)" "$(cfg e3)" "$(cfg e4)"; py scripts/study.py plot e5 ;;
  e6) sweep "$(cfg e6)" cpu; sweep "$(cfg e6_opt)" cpu
      py scripts/study.py analyze e6 "$(cfg e6)" "$(cfg e6_opt)"; py scripts/study.py plot e6 ;;
  all) for e in e1 e2 e3 e4 e5 e6; do "$SELF" "$e" ${2:-}; done ;;
  *) usage ;;
esac
