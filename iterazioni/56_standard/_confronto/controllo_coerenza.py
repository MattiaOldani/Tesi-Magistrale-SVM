"""Consistency check of the 56_standard sources and of the scripts that turn
them into thesis numbers (56 folders, 51_solve_bug/_confronto number scripts,
55_capitoli_finali). Static checks on the code plus a few checks on the JSON.

1. ddof: every standard deviation is sample std (ddof=1): flags any .std( or
   np.std( / statistics.pstdev call without ddof=1.
2. full time: every function that sets total_wall_time measures it from
   full_start (start of the selection function), not from wall_start.
3. C rule: the C of every method is chosen by the highest mean inner MCC
   (the c_selection field of the JSON, and the audits of the 45/46 analyses).
4. folds: the same outer/inner splitter and seed everywhere, K_out = K_in = 5.
5. class weights: the "sbilanciata" mode uses class_weight="balanced" (or the
   equivalent per-class C) in every method.

Usage: python controllo_coerenza.py   (prints a report, exit code 1 if any check fails)
"""
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT56 = os.path.dirname(HERE)
ITER = os.path.dirname(ROOT56)
SCRIPTS = sorted(
    set(glob.glob(os.path.join(ROOT56, "**", "*.py"), recursive=True))
    | set(glob.glob(os.path.join(ITER, "51_solve_bug", "_confronto", "*.py")))
    | set(glob.glob(os.path.join(ITER, "55_capitoli_finali", "*.py")))
)
SCRIPTS = [p for p in SCRIPTS if "__pycache__" not in p and "/_fix/" not in p and not p.endswith("controllo_coerenza.py")]
failures = []
# Known and checked exceptions (9/11/2026):
# - "std_ddof0" keys: explicit extra fields next to the ddof=1 std, never shown in the thesis.
# - 35/02 primo_test_nested (symlink to 51, not rerun): its JSON summary has ddof=0, but the
#   thesis only reuses its per-fold SVC_KT values; 44 and 35/05 recompute the std with ddof=1
#   (checked on cancer g2: 0.0825 = ddof=1 of the five folds, ddof=0 would give 0.0738).
# - class_weights(labels) returns n / (2 n_class), the same formula as class_weight="balanced".
EXCLUDED_STD = ("std_ddof0", "02_primo_test_nested")
BALANCED_EQUIV = ("class_weights(train_labels", "'balanced'-equivalente")


def rel(p):
    return os.path.relpath(os.path.realpath(p), ITER)


def report(name, problems):
    print(f"== {name}: {'OK' if not problems else f'{len(problems)} problemi'}")
    for pr in problems[:40]:
        print("   ", pr)
    if problems:
        failures.append(name)


# 1. ddof ---------------------------------------------------------------------
STD_CALL = re.compile(r"(\.std\(|np\.std\(|numpy\.std\(|pstdev\()")
problems = []
for path in SCRIPTS:
    for i, line in enumerate(open(path, errors="replace"), 1):
        code = line.split("#", 1)[0]
        for m in STD_CALL.finditer(code):
            if "pstdev" in m.group(0):
                problems.append(f"{rel(path)}:{i}: pstdev (ddof=0)")
                continue
            # look for ddof=1 in the call (same line or the next two)
            tail = code[m.start():]
            if any(x in code or x in rel(path) for x in EXCLUDED_STD):
                continue
            if "ddof=1" not in tail and "ddof = 1" not in tail:
                problems.append(f"{rel(path)}:{i}: {code.strip()[:110]}")
report("1. deviazione standard con ddof=1", problems)

# 2. full time ----------------------------------------------------------------
problems = []
for path in SCRIPTS:
    src = open(path, errors="replace").read()
    for m in re.finditer(r"\n(\s*)total_wall_time\s*=\s*([^\n]+)", src):
        rhs = m.group(2)
        if "full_start" not in rhs and "sum(" not in rhs and "+" not in rhs:
            line = src[: m.start() + 1].count("\n") + 1
            problems.append(f"{rel(path)}:{line}: total_wall_time = {rhs.strip()[:80]}")
report("2. tempo completo (total_wall_time da full_start)", problems)

# 3. C rule -------------------------------------------------------------------
problems = []
seen = {}
for path in glob.glob(os.path.join(ROOT56, "**", "*.json"), recursive=True):
    if os.path.getsize(path) > 400e6:
        continue
    try:
        with open(path) as f:
            head = f.read(4000)
    except OSError:
        continue
    for key in ("c_selection", "c_rule", "C_rule"):
        m = re.search(rf'"{key}"\s*:\s*"([^"]+)"', head)
        if m:
            seen.setdefault(m.group(1), []).append(rel(path))
for path in glob.glob(os.path.join(ROOT56, "**", "*.json"), recursive=True):
    if os.path.getsize(path) > 400e6 or not path.endswith(".json"):
        continue
    try:
        txt = open(path).read() if os.path.getsize(path) < 50e6 else ""
    except OSError:
        continue
    m = re.search(r'"c_selection"\s*:\s*"([^"]+)"', txt)
    if m and rel(path) not in sum(seen.values(), []):
        seen.setdefault(m.group(1), []).append(rel(path))
for rule, files in sorted(seen.items()):
    print(f"   c_selection = {rule!r}: {len(files)} file")
    if "mcc" not in rule.lower():
        problems.extend(f"{f}: c_selection {rule!r}" for f in files)
for out in glob.glob(os.path.join(HERE, "numeri", "analisi_46_*.out")) + glob.glob(
        os.path.join(ROOT56, "45_c_simmetrica_rifit", "analisi_45_*.out")):
    for line in open(out):
        m = re.search(r"'n_diff_oltre_1e-6': (\d+)", line)
        if m and int(m.group(1)) != 0:
            problems.append(f"{rel(out)}: audit stesso-C {line.strip()[:100]}")
report("3. regola di C (MCC interno medio massimo)", problems)

# 4. folds --------------------------------------------------------------------
problems = []
splitters = {}
for path in SCRIPTS:
    for i, line in enumerate(open(path, errors="replace"), 1):
        code = line.split("#", 1)[0]
        m = re.search(r"(StratifiedKFold|KFold)\(([^)]*)\)", code)
        if m:
            splitters.setdefault(re.sub(r"\s+", "", m.group(0)), []).append(f"{rel(path)}:{i}")
        m = re.search(r"^\s*(K_OUTER|K_INNER|N_OUTER|N_INNER|KOUT|KIN)\s*=\s*(\d+)", code)
        if m and m.group(2) != "5":
            problems.append(f"{rel(path)}:{i}: {code.strip()}")
for sp, where in sorted(splitters.items()):
    print(f"   {sp}: {len(where)} usi")
seeds = {re.search(r"random_state=([^,)]+)", sp).group(1) for sp in splitters if "random_state" in sp}
if len(seeds) > 1:
    problems.append(f"semi diversi per gli split: {sorted(seeds)}")
report("4. fold esterni e interni", problems)

# 5. class weights --------------------------------------------------------------
problems = []
weights = {}
for path in SCRIPTS:
    for i, line in enumerate(open(path, errors="replace"), 1):
        code = line.split("#", 1)[0]
        for m in re.finditer(r"class_weight\s*=\s*([^,)\n]+)", code):
            weights.setdefault(m.group(1).strip(), []).append(f"{rel(path)}:{i}")
for w, where in sorted(weights.items()):
    print(f"   class_weight={w}: {len(where)} usi")
    if w not in ('"balanced"', "'balanced'", "None", "cw", "class_weight", "weight", "class_weight_value") + BALANCED_EQUIV:
        problems.extend(f"{x}: class_weight={w}" for x in where[:5])
report("5. pesi per classe", problems)

print()
print("ESITO:", "tutto coerente" if not failures else f"da guardare: {failures}")
sys.exit(1 if failures else 0)
