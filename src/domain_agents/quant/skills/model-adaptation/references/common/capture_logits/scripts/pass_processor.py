#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Skill-side ``pass`` processor used by the final-logits capture runs.

Importing this module registers ``type: pass`` so a practice can end its
``spec.process`` list with ``{type: pass}``.  The processor does nothing to the
weights: its only job is to forward the current decoder layer once more after
the processors listed before it.

That ordering is what makes the capture meaningful:

* ``process: [{type: pass}]``            -> the layer output of the float model;
* ``process: [<smooth>, {type: pass}]``  -> the layer output of the smoothed
  weights, because the Smooth processor applies its per-layer transform in its
  ``postprocess`` hook, before ``pass`` runs.

The adapter's ``generate_model_forward`` appends the capture tail after its
layer loop, so the tensor it records is exactly the output that ``pass`` fed
into the next layer.
"""

from typing import Any, Literal

from torch import nn

from msmodelslim.core.quantization_algorithm.base import (
    AutoProcessorConfig,
    AutoSessionProcessor,
)
from msmodelslim.core.quantization_schema.qal.qregistry import QABCRegistry


class PassConfig(AutoProcessorConfig):
    """Configuration for the pass-through processor."""

    type: Literal["pass"] = "pass"


@QABCRegistry.register(dispatch_key=PassConfig, abc_class=AutoSessionProcessor)
class PassProcessor(AutoSessionProcessor):
    """Re-run the current layer without touching its weights."""

    def __init__(
        self, model: nn.Module, config: PassConfig, adapter: Any = None, **kwargs: Any
    ) -> None:
        super().__init__(model)
        self.config = config
        self.adapter = adapter

    def is_data_free(self) -> bool:
        return False

    def support_distributed(self) -> bool:
        return True
