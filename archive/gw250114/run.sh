#!/bin/bash
# Run with the isolated ringdown environment; 4 XLA host devices so the 4 NUTS chains run in parallel.
export XLA_FLAGS="--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /scratch/rvnd2/gw250114/venv/bin/python -W ignore "$@"
