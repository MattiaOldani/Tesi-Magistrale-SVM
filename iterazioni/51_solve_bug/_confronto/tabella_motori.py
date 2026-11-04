# Chapter 4 engine table: median selection time (s, no failed/timed out) per
# engine and dataset, failures out of 90, from a 35_sistemazione_tesi folder.
import json, statistics as st, sys
root = sys.argv[1]
DS = ["cancer", "churn", "german", "ionosphere", "sonar"]
rows = {}
for ds in DS:
    for r in json.load(open(f"{root}/04_scelta_motore/{ds}/scelta_motore_{ds}.json"))["svm"]:
        e = rows.setdefault(r["engine"], {"t": {x: [] for x in DS}, "f": 0})
        if r["failed"] or r["timed_out"]:
            e["f"] += bool(r["failed"])
        else:
            e["t"][ds].append(r["total_wall_time"])
for eng, e in rows.items():
    print(f"{eng:24}", " ".join(f"{st.median(e['t'][x]):6.1f}" for x in DS), e["f"])
