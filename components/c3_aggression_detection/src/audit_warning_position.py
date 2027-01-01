"""Retrospective context-position control. Reads frozen diagnostics; never fits."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def run(root):
    runs = root / "outputs/cpu_temporal_pairwise_final_v1"
    out = root / "outputs/early_warning_evidence_audit_v1"
    policies = json.loads((runs / "trial_diagnostics.json").read_text())["diagnostics"]
    cohort = policies["redid_and_short_controls"]["temporal_pairs_03"]["sources"]
    events = [row for row in cohort if row["contact_s"] is not None]
    controls = [row for group in policies.values() for row in group["temporal_pairs_03"]["sources"]
                if row["contact_s"] is None]
    # Retrospective sanity check suggested by the known 6.5s cropping protocol.
    # This intentionally artificial policy fires once at 4s into EVERY recording.
    def timer_hit(contact, origin):
        return 1 <= contact - (origin + 4) <= 3

    exposure = sum(row["end_s"] - row["start_s"] for row in controls)
    alarms = sum(row["end_s"] - row["start_s"] >= 4 for row in controls)
    report = {
        "event_count": len(events),
        "clip_start_timer_hits": sum(timer_hit(r["contact_s"], r["start_s"]) for r in events),
        "original_video_start_timer_hits": sum(timer_hit(r["contact_s"], 0) for r in events),
        "control_alarms": alarms, "control_seconds": exposure,
        "control_alarms_per_hour": alarms * 3600 / exposure,
    }
    # Compare each source with itself using raw usable scores. Equal source weight.
    # Earlier [-5,-3) vs target [-3,-1]; missing scores are not zeros.
    for policy in ("mean_ranking_control", "temporal_pairs_03"):
        by_source = defaultdict(list)
        with (runs / f"redid_and_short_controls_{policy}_scores.csv").open() as rows:
            for row in csv.DictReader(rows):
                if row["score"]:
                    by_source[row["source"]].append((float(row["t_s"]), float(row["score"])))
        per_source = []
        for row in events:
            offsets = [(round(t - row["contact_s"], 6), score) for t, score in by_source[row["source"]]]
            earlier = [s for t,s in offsets if -5 <= t < -3]
            target = [s for t,s in offsets if -3 <= t <= -1]
            if earlier and target:
                wins = mean((b > a) + 0.5 * (a == b) for a in earlier for b in target)
                per_source.append({"source":row["source"], "earlier_n":len(earlier),
                                   "target_n":len(target), "rank_fraction":wins})
        report[policy] = {"comparable_sources":len(per_source),
                          "mean_within_source_rank_fraction":mean(r["rank_fraction"] for r in per_source),
                          "median_within_source_rank_fraction":median(r["rank_fraction"] for r in per_source),
                          "details":per_source}
    release = out / "UCFCrime_Train.json"
    annotations = json.loads(release.read_bytes())
    fights = {k:v for k,v in annotations.items() if k.startswith("Fighting")}
    report["uca_original_train"] = {
        "release_url":"https://raw.githubusercontent.com/Xuange923/Surveillance-Video-Understanding/main/UCF%20Annotation/json/UCFCrime_Train.json",
        "sha256":hashlib.sha256(release.read_bytes()).hexdigest(),
        "video_ids":len(annotations), "fighting_ids":len(fights),
        "fighting_caption_count":sum(len(r["sentences"]) for r in fights.values()),
        "fighting_keys":sorted({k for r in fights.values() for k in r}),
        "caption_span_count_mismatches":sum(len(r["timestamps"]) != len(r["sentences"]) for r in fights.values())
    }
    return report


if __name__ == "__main__":
    print(json.dumps(run(Path(__file__).resolve().parents[1]), indent=2))
