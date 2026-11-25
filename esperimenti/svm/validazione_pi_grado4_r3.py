import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

import validazione_pi_kernel_fisso as m40

m40.DEGREES = [4]
m40.R_BY_DEGREE = {2: 3, 3: 4, 4: 3}

if __name__ == "__main__":
    m40.main()
