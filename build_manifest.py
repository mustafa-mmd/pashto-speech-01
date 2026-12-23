"""Common Voice TSVs -> leak-free JSONL manifests. Packs same-speaker clips up to 20 s."""
import csv, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
from pashto_norm import normalize, is_clean

csv.field_size_limit(10**8)
CV = Path(sys.argv[1])      # folder holding train.tsv, dev.tsv, test.tsv, clips/
BANNED = Path(sys.argv[2])  # one sentence per line: FLEURS dev+test, your own eval sets
CAP_PER_SPEAKER, MAX_SEC, MAX_HOURS = 300, 20.0, 100
random.seed(13)


def rows(name):
    with open(CV / name, encoding="utf-8") as f:
        yield from csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)


dur = {r["clip"]: int(r["duration[ms]"]) / 1000 for r in rows("clip_durations.tsv")}
fleurs_text = {normalize(l) for l in BANNED.read_text(encoding="utf-8").splitlines() if l.strip()}
held_text = set(fleurs_text)
held_spk, test_text, test_spk = set(), set(), set()
for split in ("dev.tsv", "test.tsv"):
    for r in rows(split):
        t = normalize(r["sentence"])
        held_text.add(t)
        held_spk.add(r["client_id"])
        if split == "test.tsv":
            test_text.add(t)
            test_spk.add(r["client_id"])


def usable(split, banned_text, banned_spk):
    by_spk = defaultdict(list)
    drops, bad_chars = Counter(), Counter()
    data = list(rows(split))
    random.shuffle(data)
    for r in data:
        text, spk, d = normalize(r["sentence"]), r["client_id"], dur.get(r["path"], 0)
        if spk in banned_spk:
            drops["spk"] += 1
            continue
        if text in banned_text:
            drops["text"] += 1
            continue
        if not is_clean(text):
            drops["dirty"] += 1
            bad_chars.update(c for c in text if not is_clean(c))
            continue
        if not 0.8 <= d <= MAX_SEC:
            drops["dur"] += 1
            continue
        if len(by_spk[spk]) >= CAP_PER_SPEAKER:
            drops["cap"] += 1
            continue
        by_spk[spk].append((str(CV / "clips" / r["path"]), text, d))
    print(f"{split} drops: {dict(drops)}  top_bad_chars: {bad_chars.most_common(10)}")
    return by_spk


def pack(by_spk, concat):
    out = []
    for spk, clips in by_spk.items():
        cur, text, total = [], [], 0.0
        for path, t, d in clips:
            gap = 0.2 if cur else 0.0
            if cur and (not concat or total + gap + d > MAX_SEC):
                out.append({"audio": cur, "text": " ".join(text), "speaker": spk, "sec": total})
                cur, text, total, gap = [], [], 0.0, 0.0
            cur.append(path)
            text.append(t)
            total += gap + d
        if cur:
            out.append({"audio": cur, "text": " ".join(text), "speaker": spk, "sec": total})
    random.shuffle(out)
    return out


def write(name, items, hours=None):
    total = 0.0
    with open(name, "w", encoding="utf-8") as f:
        for it in items:
            if hours and total >= hours * 3600:
                break
            total += it["sec"]
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{name}: {total/3600:.1f} h")


write("train.jsonl", pack(usable("train.tsv", held_text, held_spk), concat=True), MAX_HOURS)
write("dev.jsonl", pack(usable("dev.tsv", fleurs_text | test_text, test_spk), concat=False)[:500])