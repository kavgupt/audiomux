"""Internal array type aliases.

We standardise on ``float64`` for every intermediate so that finite-difference
gradient checks stay meaningful and mypy has a concrete dtype to reason about.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]
