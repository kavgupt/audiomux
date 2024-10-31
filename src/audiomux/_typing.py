"""Internal array type aliases.

We standardise on ``float64`` for every intermediate so that finite-difference
gradient checks stay meaningful and mypy has a concrete dtype to reason about.
``ArrayLike`` is re-exported for the public "front door" functions that happily
accept lists, tuples or arrays of any float dtype.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]

__all__ = ["Array", "ArrayLike", "IntArray"]
