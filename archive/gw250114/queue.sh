#!/bin/bash
# Run the jobs in jobs.txt, four at a time (each runs its 4 chains on single-threaded XLA devices).
cd "$(dirname "$0")"
run_one() {
    set -- $1
    name="$1"; [ "$3" = "--dw" ] && name="$1_dw"
    [ -f "results/$name/t$2.npz" ] && exit 0
    ./run.sh rerun.py "$@" > "logs/${name}_t$2.log" 2>&1 && grep "t_M:" "logs/${name}_t$2.log" || echo "FAILED $*"
}
export -f run_one
xargs -P 4 -I{} bash -c 'run_one "{}"' < "${1:-jobs.txt}"
echo "QUEUE DONE"
