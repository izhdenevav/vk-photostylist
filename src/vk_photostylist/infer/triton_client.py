import requests

from vk_photostylist.infer.styles import Style


DEFAULT_TRITON_URL = "http://127.0.0.1:8000"
DEFAULT_MODEL_NAME = "style_classifier"


class TritonStyleClient:
    """Lightweight HTTP client for Triton Inference Server (v2 protocol)."""

    def __init__(
        self,
        server_url: str = DEFAULT_TRITON_URL,
        model_name: str = DEFAULT_MODEL_NAME,
        timeout: int = 30,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.model_name = model_name
        self.timeout = timeout

    @property
    def infer_url(self) -> str:
        return f"{self.server_url}/v2/models/{self.model_name}/infer"

    def is_ready(self) -> bool:
        response = requests.get(
            f"{self.server_url}/v2/health/ready",
            timeout=self.timeout,
        )
        return response.status_code == 200

    @staticmethod
    def build_payload(text: str) -> dict:
        return {
            "inputs": [
                {
                    "name": "TEXT",
                    "shape": [1, 1],
                    "datatype": "BYTES",
                    "data": [text],
                }
            ],
            "outputs": [{"name": "STYLE"}],
        }

    @staticmethod
    def parse_response(payload: dict) -> Style:
        outputs = payload.get("outputs", [])
        if not outputs:
            return Style.DEFAULT
        data = outputs[0].get("data", [])
        if not data or not isinstance(data[0], str):
            return Style.DEFAULT
        try:
            return Style(data[0])
        except ValueError:
            return Style.DEFAULT

    def classify(self, text: str) -> Style:
        cleaned = text.strip()
        if not cleaned:
            return Style.DEFAULT

        response = requests.post(
            self.infer_url,
            json=self.build_payload(cleaned),
            timeout=self.timeout,
        )
        response.raise_for_status()
        return self.parse_response(response.json())
