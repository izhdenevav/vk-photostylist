import os
from pathlib import Path

import numpy as np
import triton_python_backend_utils as pb_utils

from vk_photostylist.infer.local_classifier import LocalStyleClassifier


class TritonPythonModel:
    """Triton Inference Server Python backend for Qwen2.5-1.5B style classification."""

    def initialize(self, args: dict) -> None:
        model_dir = Path(os.getenv("STYLE_MODEL_DIR", "/model_weights"))
        self.classifier = LocalStyleClassifier(model_dir=model_dir)

    def execute(self, requests: list) -> list:
        responses = []
        for request in requests:
            input_tensor = pb_utils.get_input_tensor_by_name(request, "TEXT")
            raw_batch = input_tensor.as_numpy()

            styles = []
            for item in raw_batch.reshape(-1):
                text = (
                    item.decode("utf-8")
                    if isinstance(item, (bytes, bytearray))
                    else str(item)
                )
                styles.append(self.classifier.classify(text).value.encode("utf-8"))

            output_array = np.array(styles, dtype=object).reshape(raw_batch.shape)
            output_tensor = pb_utils.Tensor("STYLE", output_array)
            responses.append(pb_utils.InferenceResponse(output_tensors=[output_tensor]))
        return responses

    def finalize(self) -> None:
        self.classifier = None
