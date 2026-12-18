"""Inventory public UCA train captions only. No labels are generated."""
import hashlib
import json
import re
from pathlib import Path


def inventory(raw):
    videos = {k: v for k, v in json.loads(raw).items() if k.startswith("Fighting")}
    if not videos or any(set(v) != {"duration", "timestamps", "sentences"} for v in videos.values()):
        raise ValueError("Unexpected UCA schema. Recheck release manually.")
    words = re.compile(r"\b(?:argu(?:e|es|ed|ing|ment|ments)|quarrel\w*|confront\w*)\b", re.I)
    mentions = total = invalid = sources = 0
    for video in videos.values():
        hits = 0
        for (start, end), sentence in zip(video["timestamps"], video["sentences"], strict=True):
            total += 1
            invalid += not (0 <= start < end <= video["duration"])
            hits += bool(words.search(sentence))
        sources += hits > 0
        mentions += hits
    return dict(sha256=hashlib.sha256(raw).hexdigest(), fighting_train_sources=len(videos),
                captions=total, invalid_intervals=invalid, mention_sources=sources,
                mention_captions=mentions, regex=words.pattern,
                fields=sorted(next(iter(videos.values()))),
                conclusion="No structured precursor and first-contact pair. Word matches are not labels.")


if __name__ == "__main__":
    source = Path("outputs/early_warning_evidence_audit_v1/UCFCrime_Train.json")
    print(json.dumps(inventory(source.read_bytes()), indent=2))
