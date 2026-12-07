import logging
from pathlib import Path

import onnxruntime as ort

from vk_photostylist.sam.inference.onnx import ONNXInferenceEngine

_LOGGER = logging.getLogger(__name__)


class TensorRTInferenceEngine(ONNXInferenceEngine):
    def _create_session(
        self,
        model_path: Path | str,
    ) -> ort.InferenceSession:
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        cache_path = Path(".trt_cache")
        cache_path.mkdir(exist_ok=True)

        trt_provider_options = {
            "trt_fp16_enable": "True",
            "trt_engine_cache_enable": "True",
            "trt_engine_cache_path": str(cache_path.resolve()),
        }

        try:
            import os
            import sys

            trt_libs_dir = Path(sys.prefix) / "Lib" / "site-packages" / "tensorrt_libs"

            if trt_libs_dir.exists() and hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(trt_libs_dir))

            session = ort.InferenceSession(
                model_path,
                providers=[
                    ("TensorrtExecutionProvider", trt_provider_options),
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
                sess_options=options,
            )

            active_providers = session.get_providers()
            _LOGGER.info(f"Session created. Active providers: {active_providers}")

            return session
        except Exception as e:  # noqa: BLE001
            _LOGGER.warning(f"TensorRT is not available, falling back to ONNX: {e}")
            return super()._create_session(model_path)
