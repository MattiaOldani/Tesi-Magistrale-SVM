"""47: nested PI search of 40 (kernel fisso) rerun at degree 4 only with order
r=3 instead of r=4. With the standard 56 numbers the direct protocol of the
order choice (46/analisi_46_scelta_r) gives, at degree 4, r=3 within 0.003 MCC
of the exhaustive scan at 2.3x, against r=4 at 0.010 and 1.7x.

Same code as 40 (imported, not copied): only DEGREES and R_BY_DEGREE change.
Run inside kernel_fisso/<name>/:  python3 ../../svm_47_grado4_r3.py <name>
Output: validazione_finale_pi_<name>.json with degree 4 only; unisci_47.py merges
it into the 40 JSON, then 46 refits degree 4."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "40_validazione_PI", "kernel_fisso"))

import svm_40_kernel_fisso_pi as m40  # noqa: E402

m40.DEGREES = [4]
m40.R_BY_DEGREE = {2: 3, 3: 4, 4: 3}

if __name__ == "__main__":
    m40.main()
