#!/bin/bash
# On Tent: run CUDA nedo (graph + no-graph) and the port (webgpu, cuda, cpu) on one example for N steps, saving every step.
# usage: tests/run_parity.sh <example> <steps> [cpu_steps]   -> ~/parity/<example>/<timestamp>/
set -e
ex=$1; steps=$2; cpu_steps=${3:-0}
NEDO=~/nedo; PORT=$(cd "$(dirname "$0")/.." && pwd); OUT=~/parity/$ex/$(date +%Y%m%d-%H%M%S); mkdir -p $OUT
cfg=$NEDO/examples/configs/$ex.yaml
for g in true false; do
  $NEDO/.venv/bin/python - "$cfg" "$NEDO/examples/configs/_parity-$ex-graph-$g.yaml" "$steps" "$g" <<'PY'
import sys, yaml
src, dst, steps, graph = sys.argv[1:]
d = yaml.safe_load(open(src)); d["save_stride"] = 1; d["check_stride"] = 30; d["steps"] = int(steps)
d.setdefault("solver", {})["cuda_graph"] = graph == "true"
yaml.safe_dump(d, open(dst, "w"))
PY
done
P=$NEDO/examples/configs/_parity-$ex-graph-true.yaml
for g in true false; do
  (cd $NEDO && .venv/bin/python infer.py --config examples/configs/_parity-$ex-graph-$g.yaml --weights checkpoints/2026-12-05.pt --output $OUT/nedo-graph-$g > $OUT/nedo-graph-$g.log 2>&1)
  echo "nedo graph=$g $(grep '"seconds"' $OUT/nedo-graph-$g/result.json)"
done
for d in webgpu cuda; do
  (cd $PORT && .venv/bin/python -m nedo_solver.infer --config $P --output $OUT/port-$d --device $d > $OUT/port-$d.log 2>&1) || true
  echo "port $d $(grep '"seconds"' $OUT/port-$d/result.json)"
done
if [ "$cpu_steps" != 0 ]; then
  (cd $PORT && .venv/bin/python -m nedo_solver.infer --config $P --output $OUT/port-cpu --device cpu --steps $cpu_steps > $OUT/port-cpu.log 2>&1)
  echo "port cpu $(grep '"seconds"' $OUT/port-cpu/result.json)"
fi
for r in nedo-graph-false port-webgpu port-cuda port-cpu; do
  [ -f $OUT/$r/rollout.npz ] || continue
  echo "== metrics $r vs nedo-graph-true"
  (cd $PORT && PYTHONPATH=. .venv/bin/python tests/trajectory_parity.py $OUT/nedo-graph-true/rollout.npz $OUT/$r/rollout.npz $P \
     > $OUT/metrics-$r.jsonl 2>&1; tail -1 $OUT/metrics-$r.jsonl)
done
echo "OUT=$OUT"
