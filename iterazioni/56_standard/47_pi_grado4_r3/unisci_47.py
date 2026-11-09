"""47: puts the degree-4 r=3 results into the 40 JSON (backup *.bak_r4) and
removes the degree-4 entries from the 46 checkpoint (backup *.bak_r4), so the
46 refit recomputes only degree 4. Usage: python3 unisci_47.py cancer churn"""
import json
import os
import pickle
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "40_validazione_PI", "kernel_fisso"))
import svm_40_kernel_fisso_pi as m40  # noqa: E402

for name in sys.argv[1:]:
    new_path = os.path.join(HERE, "kernel_fisso", name, f"validazione_finale_pi_{name}.json")
    old_path = os.path.join(ROOT, "40_validazione_PI", "kernel_fisso", name, f"validazione_finale_pi_{name}.json")
    new = json.load(open(new_path))
    assert new["complete"] and new["r_by_degree"]["4"] == 3, new_path
    if not os.path.exists(old_path + ".bak_r4"):
        shutil.copy2(old_path, old_path + ".bak_r4")
    old = json.load(open(old_path + ".bak_r4"))
    assert len(old["outer_folds"]) == len(new["outer_folds"]) == m40.K_OUTER
    for of, nf in zip(old["outer_folds"], new["outer_folds"]):
        for variant in ("normale", "sbilanciata"):
            of[variant]["by_degree"]["4"] = nf[variant]["by_degree"]["4"]
    for variant in ("normale", "sbilanciata"):  # summary keys carry the degree (svm_deg4_...)
        old["summary"][variant].update(new["summary"][variant])
    old["r_by_degree"] = {"2": 3, "3": 4, "4": 3}
    json.dump(old, open(old_path, "w"))

    ckpt = os.path.join(ROOT, "46_pi_rifit_regola_simmetrica", "kernel_fisso", name, f"ckpt_{name}.pkl")
    if not os.path.exists(ckpt + ".bak_r4"):
        shutil.copy2(ckpt, ckpt + ".bak_r4")
    store = pickle.load(open(ckpt + ".bak_r4", "rb"))
    kept = {k: v for k, v in store.items() if not (isinstance(k, tuple) and len(k) > 3 and k[3] == 4)}
    pickle.dump(kept, open(ckpt, "wb"))
    print(f"{name}: grado 4 sostituito nel 40, tolti {len(store) - len(kept)} task di grado 4 dal ckpt 46")
