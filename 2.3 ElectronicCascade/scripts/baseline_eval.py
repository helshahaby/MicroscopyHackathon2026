"""Official baseline (cascade_hunters.baseline, unmodified) on synthetic val / holdout and dev -> outputs/baseline_scores.json."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cascade_ai.data import setup_data
from cascade_ai.synth import load_set
from cascade_ai.evaluate import answers_from_synth, score_preds, report

setup_data()
import cascade_hunters as ch  # noqa: E402
from cascade_hunters.baseline import Baseline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
b = Baseline()
out = {}
for s in ("val", "holdout"):
    rows = load_set(ROOT / "outputs" / "synth" / s)
    res = score_preds({r["id"]: b.predict(r["didv"], r["gate"]) for r in rows}, answers_from_synth(rows))
    out[s] = dict(**{l: res[l]["near"] for l in ("easy", "medium", "hard")}, overall=res["overall"])
    print(s); print(report(res))
pre = {i: b.predict(ch.load_pseudo(i, "dev")["didv"], ch.load_pseudo(i, "dev")["gate"]) for i in ch.pseudo_ids("dev")}
res = score_preds(pre, ch.dev_answers())
out["dev"] = dict(**{l: res[l]["near"] for l in ("easy", "medium", "hard")}, overall=res["overall"])
print("dev"); print(report(res))
(ROOT / "outputs" / "baseline_scores.json").write_text(json.dumps(out, indent=1))
