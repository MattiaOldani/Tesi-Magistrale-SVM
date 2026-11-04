# 51_solve_bug: rerunning the iterations affected by the `warm_primal` bug

## The bug

Every warm engine (`WarmFold`, from `report/sesto_report/SVM_warm_start.py` and iterations 04-50) adds a column with:

```python
self.model.setObjective(self.model.getObjective() + 0.5 * new_w * new_w, gp.GRB.MINIMIZE)
```

With `Method=0` (primal simplex on the QP), after an `optimize()` Gurobi 13's `getObjective()` returns the quadratic coefficients **doubled** (1.0 instead of 0.5). The default method does not do this, which is why the cold engines are unaffected. From the first added column on, the selection QP becomes roughly `|w|^2 + C*sum(s)` instead of `0.5|w|^2 + C*sum(s)`. In practice the selection runs with a smaller effective C than the one declared.

Example from iteration 49 (cancer, outer fold 0, degree 2, C=0.001, inner fold 0):

| | objective |
|---|---|
| initial solve | 0.135303 |
| 49 engine, after one column | 0.170143 (it goes up: impossible) |
| model rebuilt from scratch with that column | 0.133879 |

Not affected: the final fits (cold barrier, model built in one go), the SVC baselines, and the cold engines (`cold_barrier`, `cold_primal`, ...).

## The fix

`_fix/sitecustomize.py`: `setObjective` keeps a Python-side copy of the expression and `getObjective` returns that copy. That is exactly what the script set, without rereading it from Gurobi. It loads automatically as `sitecustomize` because `coda.sh` puts `_fix/` on `PYTHONPATH`. Every process picks it up, including joblib workers (checked on the server).

Iterations 24 and 30 remove columns with `model.remove(var)` and then add new ones. With the cached expression this failed with `Variable not in model` (24 on 30/10, rerun in `coda_5`), so `model.remove` is patched too: it drops the removed variables' terms from the cache. Check: `_fix/verifica_remove.py` (6 columns added, 2 removed, 2 more added): the warm objective matches a cold rebuild to 1.6e-9 on the server.

The code of the iterations is **identical** to the original: only the runtime changes. Check: `_fix/verifica_fix.py` (WarmFold from 35/05 and 33, 30 columns added): the warm objective matches a cold rebuild to 3.6e-9 on the server.

## Resume after an interruption

On 30/10 at 18:43 every process on the server was killed (server stopped by the admins). From then on every remaining step can resume without recomputing finished work, and skips a dataset whose final output already exists:

- 24, 27-32: they already had a per-outer-fold checkpoint (and per-job for the fold in progress).
- 11: reuses the outer folds saved in the partial `scalato_<name>.json`.
- 26: pickles every finished outer fold (`_ckpt_outer_<i>.pkl`).
- 36 (×3): pickles every finished task (`_ckpt_<key>.pkl`).
- 43: reuses the rows already in `lanczos_vs_pi_*_queue.json` and runs only the missing (group, C) tasks.

Results do not change: each fold and task is the same computation, only skipped when already saved. The only side effect is that total wall times (e.g. `total_run_wall_time` in 11) count only the last run; the per-fold and per-task times stay correct.

## Layout

- One folder per iteration, mirroring `iterazioni/`. It holds code and datasets only, with the outputs removed, so the relative paths between iterations (`../44_...`, `../../24_...`) resolve inside here.
- Outputs of unaffected iterations used as input are copied as they were: 01-03, 35/02, 35/03 (cold engines), and `13/orange/svc_poly_scan_orange.json` (sklearn SVC only).
- `36_power_iteration/03_scelta_regola_lambda` is a symlink to `35_sistemazione_tesi/03_scelta_regola_lambda`: 36/11 reads its bare reference (35/03) at `../../03_scelta_regola_lambda`, a path that did not resolve inside here (first run on 3/11 failed with FileNotFoundError on every dataset).
- `coda.txt`: the 137 steps in dependency order. `RUN` runs an execute.sh, `PY` runs a python command, `CP` copies a reference JSON between iterations. These copies were made by hand in the original iterations: the exhaustive baselines `final_*_motore_migliore.json` from 14/15 into 16-33 and 40; 09 into 10-11; 16 into 17; 17 into 18/20/21; 18 into 20; 19 into 21; 40 into 42.
- `coda.sh`: runs the queue one step at a time. `stato.txt` records start, end and outcome. `logs/` keeps one log per step. On restart, steps already OK are skipped.

## Order

- **A.** Fixed kernel, thesis chain: 35/04-09, 44, 40 fixed, 42.
- **B.** Exhaustive baselines for the variable kernel: 15 (churn); 13, `finalize_and_merge`, then 14 `redo_final_fit` (orange); then the copies.
- **C.** Variable kernel, thesis chain: 35/10-12, 33, 37, 45, 38, 40 variable, 46, 47, 48, 49, 50.
- **D.** All the other affected iterations: 04-12, 16-32, 35/13-14, 36, 39, 41, 43.

## Iteration 30: left interrupted

On the rerun (4/11) both datasets finished the selection of outer fold 1 (all 486 combinations, saved in the checkpoint `in_progress_fold`), then crashed in the final fit (`final_fit_and_evaluate_exhaustive`). This is a pre-existing bug: with physical removal a degree-d column can survive after its degree-(d-1) parent was removed, and the degree-by-degree rebuild then does not find the parent (`ValueError ... is not in list` on churn, `KeyError: 2` on orange). Completing it would mean about 6-7 hours per outer fold per dataset, so about 2 days of server time. As in the original (stopped on 18/9), the iteration is left interrupted because it is too slow for its expected benefit.

## Thesis regeneration (4/11/2026)

- **Times from the original runs.** The rerun is 1.5-2x slower only because of the server load: parts the bug did not touch got slower too (cold_barrier final fit in 35/06: 156 to 313 ms). Some baselines (SVC_KT) were not rerun at all. Following the user's decision, the thesis uses quality metrics from this rerun and times from the original runs. `_confronto/ibrido.py` runs any analysis/plot script with this mix. It intercepts `json.load` on files under 51_solve_bug and replaces every time field with the original value at the same position. Every figure and analysis JSON of Chapters 4-6 was produced through it, e.g. `cd 44_... && python ../_confronto/ibrido.py plot_44_risultati.py <img dir>`. Where the selection path changed, the original time belongs to a slightly different computation, so it is indicative.
- **Timeouts are load-dependent.** Counts of timed-out runs and the paired points of the direct protocols are taken from the rerun: e.g. cancer degree 4 initial version 60/65 timeouts instead of 48, and the direct-protocol baseline of Chapter 5 has 12 paired points instead of 15. In `analisi_46_scelta_r.py`, sonar degree 4 has no paired task (the bare scan times out on 17/18) and is left out of the aggregate.
- **Chosen combination of Chapter 5.** With the corrected results the 12 combinations stay indistinguishable (Friedman p=0.79). The old choice (screening 0.9, filter 0.2, patience 55) drops to 6th by MCC. The user chose screening 0.8, filter 0.2, patience 34: MCC 0.664, 0.002 below the best, in 655 s against 1458. `analisi_45.py`, `plot_45_capitolo5.py` and `analisi_46_variabile.py` use it. This is also the machine for the next work (speed-up).
- `_confronto/`: `estrai.py` and `confronta.py` (old-vs-new comparison of every MCC and time leaf), `tabelle_cap4.py`, `tabella_motori.py`, `numeri_cap5*.py` and `numeri_pca.py` (numbers quoted in the chapters), and `zippa_grandi.sh` (JSONs over 100 MB zipped, or `.json.xz`, and git-ignored).
