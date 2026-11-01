#!/bin/bash
# Wait for the Fig. 2/4 queue (or until 23:30, before the machine shuts down), make the figures, and push the
# results and figures to GitHub.
cd "$(dirname "$0")"
deadline=$(date -d "today 23:30" +%s)
until sed -n '/restarted with Fig 2\/4/,$p' logs/queue.log | grep -q "QUEUE DONE" || [ "$(date +%s)" -ge "$deadline" ]; do
    sleep 60
done
date; sed -n '/restarted with Fig 2\/4/,$p' logs/queue.log
timeout 1200 ./run.sh plots.py fig2dw fig4 2>&1 | tail -3
cd ..
git add gw250114/results gw250114/figs
git commit -q -m "GW250114: Fig. 2 with the direct-wave term and Fig. 4 runs" && git push -q 2>&1 | tail -2
git log --oneline -1; git status --short | head
