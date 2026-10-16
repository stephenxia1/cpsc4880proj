# Resume the ResearchQA reproduction and add a second replicate of the key pair (DR-Tulu-8B
# alone vs DR-Tulu-8B in every harness role), as a plan for scripts/slurm/driver.sbatch.
#
# The reproduction's first job (29510895) was cancelled after 4h17m once only the DR Tulu run
# was left: it waits on Semantic Scholar's 1 request/s, so its GPUs sat mostly idle, and YCRC
# cancels GPU jobs that stay under 10% busy. The replicate runs share the job to keep the GPUs
# busy; they use OpenAlex and arXiv, not Semantic Scholar.
#
#   PLAN=scripts/plans/repro_and_replicates.sh sbatch scripts/slurm/driver.sbatch

PHI4="JUDGE_ALIAS=phi4 MOT_JUDGE_TAG=phi4 MOT_MAX_MODEL_LEN=16384"
RQA_R1="researchqa_dev__drtulu_oa_v4__r1 researchqa_dev__mot_drtulu_all_oa_v4__r1"
DS_R1="deepscholar__drtulu_v4__r1 deepscholar__mot_drtulu_all_v4__r1"

# Reference coverage for the v4 DeepScholar runs whose summaries the document-importance job
# overwrote (fixed: a metric-only rescore now keeps the other metrics)
S0=$(submit MOT_DEEPSCHOLAR_METRICS=reference_coverage \
  RUN_IDS="deepscholar__drtulu_v4__r0 deepscholar__mot_drtulu_specialists_v4__r0 deepscholar__mot_drtulu_all_v4__r0" \
  sbatch --parsable scripts/slurm/score.sbatch)

# Runs resume where they stopped, so resubmit after a timeout or an idle-GPU cancellation
for attempt in 1 2 3; do
  G=$(submit RUNS="drtulu:researchqa:0 drtulu_oa_v4:researchqa_dev:1 mot_drtulu_all_oa_v4:researchqa_dev:1 drtulu_v4:deepscholar:1 mot_drtulu_all_v4:deepscholar:1" \
    MOT_SKIP_PREFLIGHT=1 PARALLEL=1 CONCURRENCY=4 \
    sbatch --parsable --begin="$(after_reset)" scripts/slurm/generate.sbatch)
  wait_done "$G"
  case "$(sacct -j "$G" -X -n -o State | head -1 | tr -d ' ')" in TIMEOUT|CANCELLED*) ;; *) break ;; esac
done

S1=$(submit MOT_DEEPSCHOLAR_METRICS=reference_coverage RUN_IDS="$DS_R1" sbatch --parsable scripts/slurm/score.sbatch)
Q=$(submit RUN_IDS="$RQA_R1 researchqa__drtulu__r0 researchqa__qwen3__r0" sbatch --parsable scripts/slurm/score_local_judge.sbatch)
wait_done "$Q"
P=$(submit $PHI4 RUN_IDS="$RQA_R1" sbatch --parsable --constraint=gpu:a40 scripts/slurm/score_local_judge.sbatch)
wait_done "$P"
wait_done "$S0"
wait_done "$S1"
