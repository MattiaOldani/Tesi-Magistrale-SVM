#!/bin/bash
# 59: primal RBF kernel on the variable-kernel machine (truncated series of
# the Gaussian kernel, exact monomials, no column standardization), plus the
# control "exact" (same exact monomials with the polynomial coefficients, no
# RBF factors), to separate the effect of dropping the column standardization
# from the effect of the RBF weights. Both machines of chapter 8:
#   multipla: hybrid, fix 5%, patience 5      (as 58)
#   K=1:      hybrid, one column per round (rel:1e-9), patience 34 (as chapter 5)
# rbf: g in {0.01, 0.1, 1}, gamma = g/p, chosen with C by inner MCC (as SVC_RBF in 54).
# C grid extended to 1e5 (C_TOP=5, 17 values): the RBF columns are small by
# construction and the smoke tests chose the top of the old grid. SVC_RBF of 54
# is extended in the same way first: copy of its checkpoint without the SVC_RBF
# final fits, so only the 20 new configurations and the final fits run.
# Same engine as 58 (57 code aligned to 49), same outer folds, same datasets.
# Server: source ~/tesi/venv/bin/activate first (gurobipy).
cd "$(dirname "$0")"
S=../../57_selezione_multipla
export C_TOP=5
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

for name in cancer ionosphere churn orange german sonar; do
    echo "=== svc_rbf_c1e5 $name $(date '+%F %T') ==="
    ckpt=$name/ckpt_54_svc_rbf_c1e5_$name.pkl
    [ -f "$ckpt" ] || python3 - "../54_altri_classificatori/$name/ckpt_54_$name.pkl" "$ckpt" <<'EOF'
import pickle, sys
store = pickle.load(open(sys.argv[1], "rb"))
keep = {k: v for k, v in store.items() if not (k[0] == "fin" and k[3] == "SVC_RBF")}
pickle.dump(keep, open(sys.argv[2], "wb"))
print(f"checkpoint 54: {len(store)} voci, tolte {len(store) - len(keep)} finali SVC_RBF")
EOF
    (cd "$name" && KINDS=SVC_RBF SUFFIX=_svc_rbf_c1e5 N_JOBS=20 python3 ../../54_altri_classificatori/classificatori_54.py "$name") \
        || echo "!!! svc_rbf_c1e5 $name FALLITO"
done

run() {  # kernel suffix rules patiences dataset
    echo "=== $1$2 $5 $(date '+%F %T') ==="
    (cd "$5" && ENGINE=hybrid KERNEL=$1 SUFFIX=$2 RULES="$3" PATIENCES="$4" python3 $S/svm_57_batch_variabile.py "$5") \
        || echo "!!! $1$2 $5 FALLITO"
}
for name in cancer ionosphere churn orange german sonar; do
    run rbf _multipla "fix:0.05" 5 $name
    run rbf _k1 "rel:1e-9" 34 $name
done
for name in cancer ionosphere churn orange german sonar; do
    run exact _multipla "fix:0.05" 5 $name
    run exact _k1 "rel:1e-9" 34 $name
done
echo FINITO
