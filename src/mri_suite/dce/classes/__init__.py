"""DCE-MRI analysis classes: masks and images, the result container and the DCE driver."""

from __future__ import annotations

import logging

from ._common import _PROPAGATE_TAGS as _PROPAGATE_TAGS
from ._common import _acq_time_seconds as _acq_time_seconds
from ._common import _generate_uid as _generate_uid
from ._common import _t1_seconds as _t1_seconds
from ._common import _tr_seconds as _tr_seconds
from .analysis import (
    DCE as DCE,
)
from .images import ArrayContainer as ArrayContainer
from .images import DCEImage as DCEImage
from .images import NIfTIMask as NIfTIMask
from .images import VFAImage as VFAImage
from .result import (
    DCEResult as DCEResult,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DCE",
    "DCEResult",
    "DCEImage",
    "VFAImage",
    "NIfTIMask",
    "ArrayContainer",
]
