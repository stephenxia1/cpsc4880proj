# Continuation of repro_and_replicates.sh (driver 29702984, replaced), for driver.sbatch.
#
# Its GPU job 29702994 runs the ResearchQA reproduction and the replicate-1 runs. Two Qwen3
# DeepScholar replicates were started inside that job as an extra step (srun --overlap) once the
# Qwen3 ResearchQA replicates had finished, to keep the Qwen3 GPU busy. The reproduction is
# slower than planned: Semantic Scholar answers in ~2 s, but five DR Tulu runs share one
# DR Tulu server whose KV cache holds about two 40,960-token requests, so it will outlast
# gpu_devel's 6-hour limit. Every later attempt carries Qwen3 DeepScholar runs (replicates 1 and
# 2, arXiv only, so no OpenAlex quota) so that neither GPU sits idle and YCRC does not cancel it.
#
#   PLAN=scripts/plans/repro_and_replicates_cont.sh sbatch scripts/slurm/driver.sbatch

PHI4="JUDGE_ALIAS=phi4 MOT_JUDGE_TAG=phi4 MOT_MAX_MODEL_LEN=16384"
RQA_R1="researchqa_dev__drtulu_oa_v4__r1 researchqa_dev__mot_drtulu_all_oa_v4__r1 researchqa_dev__qwen3_oa_v4__r1 researchqa_dev__mot_qwen3_oa_v4__r1"
DS_DONE="deepscholar__drtulu_v4__r1 deepscholar__mot_drtulu_all_v4__r1 deepscholar__qwen3_v4__r1 deepscholar__mot_qwen3_v4__r1 deepscholar__qwen3_v4__r2 deepscholar__mot_qwen3_v4__r2"

G="${G_JOB:-29702994}"
wait_done "$G"
state=$(sacct -j "$G" -X -n -o State | head -1 | tr -d ' ')
for attempt in 1 2 3; do
  case "$state" in TIMEOUT|CANCELLED*) ;; *) break ;; esac
  G=$(submit RUNS="drtulu:researchqa:0 drtulu_oa_v4:researchqa_dev:1 mot_drtulu_all_oa_v4:researchqa_dev:1 drtulu_v4:deepscholar:1 mot_drtulu_all_v4:deepscholar:1 qwen3_v4:deepscholar:1 mot_qwen3_v4:deepscholar:1 qwen3_v4:deepscholar:2 mot_qwen3_v4:deepscholar:2" \
    MOT_SKIP_PREFLIGHT=1 PARALLEL=1 CONCURRENCY=3 \
    sbatch --parsable scripts/slurm/generate.sbatch)
  wait_done "$G"
  state=$(sacct -j "$G" -X -n -o State | head -1 | tr -d ' ')
done

# The extra step ends with its job, so finish any Qwen3 DeepScholar run left partway. One model
# only: generate.sbatch splits it over both GPUs, so neither is idle. Finished runs exit at once.
M=$(submit RUNS="qwen3_v4:deepscholar:1 mot_qwen3_v4:deepscholar:1 qwen3_v4:deepscholar:2 mot_qwen3_v4:deepscholar:2" \
  MOT_SKIP_PREFLIGHT=1 PARALLEL=1 CONCURRENCY=3 sbatch --parsable scripts/slurm/generate.sbatch)
wait_done "$M"

S1=$(submit MOT_DEEPSCHOLAR_METRICS=reference_coverage RUN_IDS="$DS_DONE" sbatch --parsable scripts/slurm/score.sbatch)
Q=$(submit RUN_IDS="$RQA_R1 researchqa__drtulu__r0 researchqa__qwen3__r0" sbatch --parsable scripts/slurm/score_local_judge.sbatch)
wait_done "$Q"
P=$(submit $PHI4 RUN_IDS="$RQA_R1" sbatch --parsable --constraint=gpu:a40 scripts/slurm/score_local_judge.sbatch)
wait_done "$P"
wait_done "$S1"
