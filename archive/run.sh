#!/bin/bash
# Run a script with one thread per process: the fits are small, and BLAS / XLA threading across parallel runs
# oversubscribes the cores (more than 100x slower).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
exec /data/vault/rvnd2/python_envs/venv/bin/python "$@"
