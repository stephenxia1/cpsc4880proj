# Locate the summary-retained (v5) DeepScholar-Bench run of the deepscholar-mot-het study
# (commit 2816e7b) on Bouchet, without a GPU. Read-only: scripts/v5/locate.py lists which group
# directories this account can read, finds suites, run directories and copies of the pipeline
# code there, checks the weights, kernel cache, vLLM env, judges and scorer data a rescore or a
# rerun would need, and reads the OpenAlex quota left on this checkout's key. Then the Slurm
# partitions and limits this account has. Prints names, counts and JSON fields only, never keys.

source scripts/common.sh   # MOT_DATA and .env (the OpenAlex key stays in the environment)
.venv/bin/python scripts/v5/locate.py || log "locate script failed"

log "slurm partitions and limits for $(id -un)"
for p in gpu_h200 gpu_rtx6000 gpu gpu_devel education_gpu; do
  scontrol show partition "$p" 2>&1 | grep -oE '(PartitionName|AllowGroups|AllowAccounts|AllowQos|DenyAccounts|QoS|MaxTime|MaxNodes|State|TotalNodes|TRES)=[^ ]*' | tr '\n' ' ' || true
  echo
done
sinfo -p gpu_h200,gpu_rtx6000 -o '%P %n %t %G %C %m' 2>&1 | head -40 || true
sacctmgr -nP show assoc where user="$(id -un)" format=Account,Partition,QOS,GrpTRES,MaxTRES,MaxJobs,MaxSubmit 2>&1 | head -20 || true
sacctmgr -nP show qos format=Name,MaxTRESPU,MaxJobsPU,MaxSubmitPU,MaxWall,GrpTRES 2>&1 | grep -iE 'gpu|h200|rtx|cpsc|course|educ|normal' | head -30 || true
log "teammate's recent Slurm jobs (names and states only)"
sacct -u cpsc4880_hyx2 -S 2026-11-25 -X -n -P -o JobID,JobName%40,Partition,State,Start,Elapsed 2>&1 \
  | grep -iE 'facet|v5|judge|qwen35|tools-|base-|gate' | tail -120 || true
log "storage"
getquota 2>&1 | head -40 || true
log "v5 locate done"
