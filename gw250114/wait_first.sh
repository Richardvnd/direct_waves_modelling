#!/bin/bash
# Exit when every job in the first block of jobs.txt has a result (or the queue has finished).
cd "$(dirname "$0")"
while true; do
    missing=0
    while read -r m k dw; do
        name="$m"; [ "$dw" = "--dw" ] && name="${m}_dw"
        [ -f "results/$name/t$k.npz" ] || missing=$((missing+1))
    done < <(head -45 jobs.txt)
    [ $missing -eq 0 ] && break
    grep -q "QUEUE DONE" logs/queue.log && break
    sleep 60
done
grep -E "FAILED" logs/queue.log; echo "first block done: $(ls results/*/*.npz | wc -l) results"; date
