"""Write configs/deepscholar_baseline/cases/<slug>/{request,scope,probe-query}.json for the multi-question study."""
import hashlib, json, sys
from pathlib import Path

VALID, PROBE, ROOT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
rows = {r["id"]: r for r in json.load(open(VALID))}
probe = json.load(open(PROBE))
# slug, ResearchQA id, preflight probe query, source paper (blocked) or None
CASES = [
    ("sentiment-control", "260063224-s10", "sentiment controlled text generation",
     {"urls": ["https://doi.org/10.18653/v1/2023.wassa-1.30", "https://aclanthology.org/2023.wassa-1.30"],
      "titles": ["How to Control Sentiment in Text Generation: A Survey of the State-of-the-Art in Sentiment-Control Techniques"],
      "note": "WASSA 2023 survey, DOI 10.18653/v1/2023.wassa-1.30 (Semantic Scholar corpus 260063224)"}),
    ("av-datasets", "174539435308835552-s2", "autonomous driving dataset lidar", None),
    ("speech-coding", "174539435613603248-s12", "neural speech codec", None),
    ("word2vec", "258832362-s3", "word embeddings word2vec", "WORD2VEC_SOURCE"),
    ("radar-dnn", "174539435410621408-s12", "radar object detection deep learning", None),
    ("cantonese-asr", "246017121-s16", "Cantonese speech recognition dataset",
     {"urls": ["https://arxiv.org/abs/2201.02419", "https://doi.org/10.48550/arXiv.2201.02419", "https://aclanthology.org/2022.lrec-1.696"],
      "titles": ["Automatic Speech Recognition Datasets in Cantonese: A Survey and New Dataset"],
      "note": "LREC 2022 survey, arXiv 2201.02419 (Semantic Scholar corpus 246017121)"}),
    ("spp-cnn", "174539435613601007-s4", "spatial pyramid pooling convolutional network", None),
    ("lowres-face", "174539435308831603-s18", "low resolution face recognition", None),
]
WORD2VEC = json.loads(sys.argv[4]) if len(sys.argv) > 4 else None
for slug, rid, pq, src in CASES:
    if src == "WORD2VEC_SOURCE":
        src = WORD2VEC
    r = rows[rid]
    d = ROOT / slug; d.mkdir(parents=True, exist_ok=True)
    request = {"example_id": hashlib.md5(r["query"].encode()).hexdigest(), "benchmark": "researchqa",
               "prompt": r["query"], "original_id": rid}
    if src:
        request["blocked_urls"], request["blocked_titles"] = src["urls"], src["titles"]
    (d / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    share = probe[rid]["share"]
    scope = {
        "scope": "approved_nonbiological_development",
        "request_sha256": hashlib.sha256((d / "request.json").read_bytes()).hexdigest(),
        "existing_dataset_provenance": (
            f"ResearchQA validation split (realliyifei/ResearchQA @87cdd81df0c5ea96de293859233e8e64dac3d168, valid.json), "
            f"row {rid}; development data, not the test set; outside the fixed 50-question researchqa_dev sample"),
        "approval_reference": ("Project owner's go-ahead (2026-11-23, Claude Code session_016WiKqmfYuxdq2vQujGmAW4) to run "
                               "the pre-registered multi-question hop study (reports/hop-multiquestion-preregistration.md)"),
        "selection_rationale": (
            f"Chosen from question text and field metadata only (rubric not read): field {r['field']}; OpenAlex probe share "
            f"{share:.3f} of the references of the five most relevant works have an arXiv version (anchors: neuron-ablation "
            f"question 0.346, battery question 0.040); one of the top eight AI/NLP/vision/speech/signal questions by that share"),
        "original_id": rid,
        "source_paper_blocked": src["note"] if src else "source paper not identifiable from the row id; none blocked (as for the battery question)",
        "non_biological_scope_confirmed": True,
    }
    (d / "scope.json").write_text(json.dumps(scope, indent=2) + "\n")
    (d / "probe-query.json").write_text(json.dumps({"query": pq, "query_sha256": hashlib.sha256(pq.encode()).hexdigest(),
                                                    "source_example_id": request["example_id"]}, indent=2) + "\n")
    print(f"{slug:18s} {rid:24s} share {share:.3f} blocked={'yes' if src else 'no'} | {r['query'][:80]}")
