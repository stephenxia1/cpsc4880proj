# Fair-comparison runs for mot_v4 (see the plan doc's "Fair comparison" section), as a plan for
# scripts/slurm/driver.sbatch. Already done before this plan: ResearchQA dev for drtulu_oa r1 and
# the v4 harness (job 29442099, both judges), and DeepScholar v4 harness (job 29448410).
# Ends with the ResearchQA test-set reproduction, once the S2 key arrived (2026-10-13).
#
#   C_JOB=29448410 PLAN=scripts/plans/fair_v4.sh sbatch scripts/slurm/driver.sbatch

DS="MOT_SKIP_PREFLIGHT=1 PARALLEL=1 CONCURRENCY=3"   # arXiv's shared queue: few concurrent queries
PHI4="JUDGE_ALIAS=phi4 MOT_JUDGE_TAG=phi4 MOT_MAX_MODEL_LEN=16384"
RB="researchqa_dev__qwen3_oa_v4__r0 researchqa_dev__drtulu_oa_v4__r0 researchqa_dev__mot_drtulu_all_oa_v4__r0"

# DeepScholar v4 harness: reference coverage once its runs are done
if [ -n "${C_JOB:-}" ]; then wait_done "$C_JOB"; fi
SC=$(submit MOT_DEEPSCHOLAR_METRICS=reference_coverage \
  RUN_IDS="deepscholar__mot_qwen3_v4__r0 deepscholar__mot_drtulu_specialists_v4__r0" \
  sbatch --parsable scripts/slurm/score.sbatch)

# ResearchQA dev: fair baselines and the all-DR Tulu harness, on a fresh OpenAlex quota
B=$(submit RUNS="qwen3_oa_v4:researchqa_dev:0 drtulu_oa_v4:researchqa_dev:0 mot_drtulu_all_oa_v4:researchqa_dev:0" \
  MOT_SKIP_PREFLIGHT=1 PARALLEL=1 CONCURRENCY=8 \
  sbatch --parsable --begin="$(after_reset)" scripts/slurm/generate.sbatch)
wait_done "$B"

# Then, side by side: both judges on B (education_gpu) and DeepScholar's fair runs (gpu_devel)
QB=$(submit RUN_IDS="$RB" sbatch --parsable scripts/slurm/score_local_judge.sbatch)
D=$(submit RUNS="qwen3_v4:deepscholar:0 drtulu_v4:deepscholar:0 mot_drtulu_all_v4:deepscholar:0" $DS \
  sbatch --parsable scripts/slurm/generate.sbatch)
wait_done "$QB"
PB=$(submit $PHI4 RUN_IDS="$RB" sbatch --parsable --constraint=gpu:a40 scripts/slurm/score_local_judge.sbatch)
wait_done "$D"
SD=$(submit MOT_DEEPSCHOLAR_METRICS=reference_coverage \
  RUN_IDS="deepscholar__qwen3_v4__r0 deepscholar__drtulu_v4__r0 deepscholar__mot_drtulu_all_v4__r0" \
  sbatch --parsable scripts/slurm/score.sbatch)

# Document importance needs OpenAlex lookups (cached across runs); it fills in over several days
I=$(submit MOT_DEEPSCHOLAR_METRICS=document_importance \
  RUN_IDS="deepscholar__drtulu_v4__r0 deepscholar__mot_drtulu_all_v4__r0 deepscholar__mot_drtulu_specialists_v4__r0" \
  sbatch --parsable --begin="$(after_reset)" --dependency=afterany:"$SD" scripts/slurm/score.sbatch)
# Phase 1 reproduction: DR-Tulu-8B and Qwen3-8B on the 776-question ResearchQA test set with
# Semantic Scholar (free key, 1 request/s across all our jobs: this is the only S2 job in the
# plan). A run that hits gpu_devel's 6-hour limit resumes where it stopped, so resubmit on a
# timeout. Scored with the open Qwen3 judge for now; the official gpt-4.1-mini score needs credits.
for attempt in 1 2 3; do
  R=$(submit RUNS="drtulu:researchqa:0 qwen3:researchqa:0" PARALLEL=1 CONCURRENCY=8 \
    sbatch --parsable scripts/slurm/generate.sbatch)
  wait_done "$R"
  [ "$(sacct -j "$R" -X -n -o State | head -1 | tr -d ' ')" = "TIMEOUT" ] || break
done
wait_done "$PB"   # education_gpu takes one job at a time
QR=$(submit RUN_IDS="researchqa__drtulu__r0 researchqa__qwen3__r0" sbatch --parsable scripts/slurm/score_local_judge.sbatch)
wait_done "$QR"
wait_done "$SC"
wait_done "$SD"
