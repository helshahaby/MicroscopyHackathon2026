"""Print a compact structural summary of a JSON file (keys, types, short values)."""
import json, sys

def walk(o, pre="", depth=0, maxd=6):
    if depth > maxd:
        return
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, (dict, list)):
                n = len(v)
                print(f"{pre}{k}: <{type(v).__name__} len={n}>")
                if isinstance(v, list) and n > 8:
                    s = json.dumps(v[:3])[:150]
                    print(f"{pre}  first3: {s}")
                else:
                    walk(v, pre + "  ", depth + 1, maxd)
            else:
                s = json.dumps(v)
                if len(s) > 220:
                    s = s[:220] + "..."
                print(f"{pre}{k}: {s}")
    elif isinstance(o, list):
        for i, v in enumerate(o[:8]):
            if isinstance(v, (dict, list)):
                print(f"{pre}[{i}]")
                walk(v, pre + "  ", depth + 1, maxd)
            else:
                print(f"{pre}[{i}]: {json.dumps(v)[:200]}")

for p in sys.argv[1:]:
    print("#####", p)
    with open(p, encoding="utf-8") as f:
        walk(json.load(f))
