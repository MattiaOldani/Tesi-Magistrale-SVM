"""53 - entry point: applies the shrinking patch (shrink53.py), routes the
selection tasks through its wrappers so that the joblib workers get the patch
too, and runs the 49 main.

Usage: inside <arm>/<dataset>/,  SHRINK=0|1 python3 ../../svm_53.py <fisso|variabile> <dataset>
"""
import shrink53

m49 = shrink53.m49
m49.run_svm_tuned_profiled = shrink53.run_svm_tuned_profiled
m49.selection_task_variable = shrink53.selection_task_variable

if __name__ == "__main__":
    print(f"53: shrinking {'ATTIVO' if shrink53.SHRINK else 'spento'} (base di confronto)", flush=True)
    m49.main()
