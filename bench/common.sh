# Общие функции скриптов замеров.

# RESULT-строку программы -> строка CSV
# impl,n,p,rep,time,gflops,resid,hpl,err,status
to_csv() {
    awk -v rep="$1" '/^RESULT/ {
        for (i = 2; i <= NF; i++) { split($i, kv, "="); v[kv[1]] = kv[2] }
        printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n", v["impl"], v["n"], v["p"], rep,
               v["time"], v["gflops"], v["resid"], v["hpl"], v["err"], v["status"]
    }'
}

csv_header() { echo "impl,n,p,rep,time,gflops,resid,hpl,err,status"; }

# run_case <csv> <rep> команда... : выполнить, вывод - в лог и CSV
run_case() {
    local csv=$1 rep=$2
    shift 2
    echo "+ $*" >&2
    "$@" 2>&1 | tee -a "$LOG" | to_csv "$rep" >>"$csv"
}

print_env() {
    echo "date: $(date -Is)"
    echo "host: $(hostname)  job: ${SLURM_JOB_ID:-}  nodes: ${SLURM_JOB_NODELIST:-}"
    lscpu | grep -E 'Model name|Socket|Core|Thread|NUMA node\(s\)|L3' || true
    free -g | head -2 || true
    gcc --version | head -1 || true
    mpirun --version 2>/dev/null | head -1 || true
    $PYTHON -c 'import numpy, mpi4py; print("numpy", numpy.__version__, "mpi4py", mpi4py.__version__)' || true
}
