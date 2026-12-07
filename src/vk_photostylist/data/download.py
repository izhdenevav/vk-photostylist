import json
import logging
import re
from pathlib import Path

import requests
from dvc.repo import Repo

from vk_photostylist.infer.styles import Style

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_PATH = ROOT / "src" / "data" / "raw" / "styles.jsonl"
HF_DATASETS_API_URL = "https://datasets-server.huggingface.co/rows"
HF_DATASET_NAME = "taesiri/PhotoshopRequests"

KEYWORD_STYLE_RULES: list[tuple[Style, tuple[str, ...]]] = [
    (
        Style.MONOCHROME,
        (
            r"\bblack\s*(and|&)\s*white\b",
            r"\bb&w\b",
            r"\bmonochrome\b",
            r"\bgrayscale\b",
        ),
    ),
    (Style.SEPIA, (r"\bsepia\b", r"\bvintage\s+brown\b", r"\bantique\b")),
    (Style.CONTRAST, (r"\bcontrast\b", r"\bmore\s+vibrant\b", r"\bpunchier\b")),
    (
        Style.FILM_GRAIN,
        (r"\bfilm\s*grain\b", r"\b35mm\b", r"\banalog\b", r"\bgrainy\b"),
    ),
    (Style.VIGNETTE, (r"\bvignette\b", r"\bdarken\s+(the\s+)?(edges|corners)\b")),
    (Style.COOL_TONE, (r"\bcool(er)?\s+tone\b", r"\bblue\s+tint\b", r"\bcolder\b")),
    (Style.WARM_TONE, (r"\bwarm(er)?\s+tone\b", r"\bgolden\s+hour\b", r"\bwarmer\b")),
    (Style.SHARPEN, (r"\bsharpen\b", r"\bsharper\b", r"\bcrisper\b", r"\bunblur\b")),
    (Style.SOFT_FOCUS, (r"\bsoft\s+focus\b", r"\bdreamy\b", r"\bsoften\b")),
    (Style.PIXELATE, (r"\bpixelat\w*\b", r"\b8-?bit\b", r"\bpixel\s+art\b")),
]


def _infer_style_from_text(text: str) -> Style:
    lowered = text.lower()
    for style, patterns in KEYWORD_STYLE_RULES:
        if any(re.search(pattern, lowered) for pattern in patterns):
            return style
    return Style.DEFAULT


def pull_from_dvc(target: Path, repo_root: Path = ROOT) -> bool:
    dvc_file = Path(f"{target}.dvc")
    if not dvc_file.is_file():
        return target.exists()

    try:
        rel_target = str(target.resolve().relative_to(repo_root.resolve()))
        with Repo(str(repo_root)) as repo:
            repo.pull(targets=[rel_target])
        return target.exists()
    except Exception as exc:  # noqa: BLE001
        logger.warning("DVC pull for %s failed: %s", target, exc)
        return target.exists()


def download_data(
    output_path: Path = DEFAULT_DATA_PATH,
    max_rows: int = 500,
    timeout: int = 20,
) -> Path:
    """Download photo-editing requests via DVC or fallback to HuggingFace open dataset."""
    output_path = Path(output_path).resolve()
    if output_path.is_file() and output_path.stat().st_size > 0:
        logger.info("Dataset already present at %s", output_path)
        return output_path

    if pull_from_dvc(output_path):
        logger.info("Pulled dataset via DVC to %s", output_path)
        return output_path

    logger.info("Fetching open dataset %s from Hugging Face...", HF_DATASET_NAME)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    page_size = 100
    offset = 0

    while len(rows) < max_rows:
        response = requests.get(
            HF_DATASETS_API_URL,
            params={
                "dataset": HF_DATASET_NAME,
                "config": "default",
                "split": "train",
                "offset": offset,
                "length": min(page_size, max_rows - len(rows)),
            },
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        batch = payload.get("rows", [])
        if not batch:
            break

        for item in batch:
            record = item.get("row", {})
            text = str(record.get("title") or record.get("prompt") or "").strip()
            if not text:
                continue
            rows.append({"text": text, "style": _infer_style_from_text(text).value})

        offset += len(batch)
        if len(batch) < page_size:
            break

    if not rows:
        raise RuntimeError(
            f"Failed to download non-empty dataset from {HF_DATASET_NAME}"
        )

    output_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    logger.info("Saved %d downloaded rows to %s", len(rows), output_path)
    return output_path


def ensure_dataset(data_path: Path = DEFAULT_DATA_PATH, repo_root: Path = ROOT) -> Path:
    data_path = Path(data_path).resolve()
    if data_path.is_file():
        return data_path
    if pull_from_dvc(data_path, repo_root=repo_root):
        return data_path
    return download_data(data_path)


def ensure_adapter(adapter_dir: Path, repo_root: Path = ROOT) -> Path:
    adapter_dir = Path(adapter_dir).resolve()
    if adapter_dir.is_dir() and (adapter_dir / "adapter_config.json").is_file():
        return adapter_dir
    pull_from_dvc(adapter_dir, repo_root=repo_root)
    return adapter_dir
