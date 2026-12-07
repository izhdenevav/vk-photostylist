import json
from pathlib import Path
import shutil
import subprocess

import fire


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ONNX_FILE = ROOT / "artifacts" / "onnx" / "model.onnx"
DEFAULT_ENGINE_FILE = ROOT / "artifacts" / "tensorrt" / "model.engine"
DEFAULT_TRT_IMAGE = "nvcr.io/nvidia/tensorrt:24.12-py3"


def build_trtexec_command(
    onnx_path: Path,
    engine_path: Path,
    fp16: bool = True,
    min_seq_len: int = 16,
    opt_seq_len: int = 256,
    max_seq_len: int = 1024,
    workspace_mib: int = 4096,
) -> list[str]:
    command = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--minShapes=input_ids:1x{min_seq_len},attention_mask:1x{min_seq_len}",
        f"--optShapes=input_ids:1x{opt_seq_len},attention_mask:1x{opt_seq_len}",
        f"--maxShapes=input_ids:1x{max_seq_len},attention_mask:1x{max_seq_len}",
        f"--memPoolSize=workspace:{workspace_mib}",
    ]
    if fp16:
        command.append("--fp16")
    return command


def _build_via_python_trt(
    onnx_path: Path,
    engine_path: Path,
    fp16: bool,
    min_seq_len: int,
    opt_seq_len: int,
    max_seq_len: int,
    workspace_mib: int,
) -> None:
    import tensorrt as trt

    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, trt_logger)

    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(idx)) for idx in range(parser.num_errors)]
        raise RuntimeError(f"Failed to parse ONNX model: {'; '.join(errors)}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, workspace_mib * 1024 * 1024
    )
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    profile = builder.create_optimization_profile()
    for input_name in ("input_ids", "attention_mask"):
        profile.set_shape(
            input_name,
            (1, min_seq_len),
            (1, opt_seq_len),
            (1, max_seq_len),
        )
    config.add_optimization_profile(profile)

    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("TensorRT failed to build serialized engine")

    engine_path.write_bytes(bytes(serialized_engine))


def export_to_tensorrt(
    onnx_path: Path | str = DEFAULT_ONNX_FILE,
    engine_path: Path | str = DEFAULT_ENGINE_FILE,
    fp16: bool = True,
    min_seq_len: int = 16,
    opt_seq_len: int = 256,
    max_seq_len: int = 1024,
    workspace_mib: int = 4096,
    use_docker: bool = False,
    docker_image: str = DEFAULT_TRT_IMAGE,
) -> dict:
    onnx_file = Path(onnx_path).resolve()
    if not onnx_file.is_file():
        raise FileNotFoundError(
            f"ONNX file not found: {onnx_file}. Run 'vk-photostylist export_onnx' first."
        )

    engine_file = Path(engine_path).resolve()
    engine_file.parent.mkdir(parents=True, exist_ok=True)

    method = "trtexec"
    if use_docker:
        method = "docker-trtexec"
        inner_cmd = build_trtexec_command(
            onnx_path=Path("/onnx") / onnx_file.name,
            engine_path=Path("/engine") / engine_file.name,
            fp16=fp16,
            min_seq_len=min_seq_len,
            opt_seq_len=opt_seq_len,
            max_seq_len=max_seq_len,
            workspace_mib=workspace_mib,
        )
        docker_cmd = [
            "docker",
            "run",
            "--rm",
            "--gpus",
            "all",
            "-v",
            f"{onnx_file.parent}:/onnx:ro",
            "-v",
            f"{engine_file.parent}:/engine",
            docker_image,
            *inner_cmd,
        ]
        subprocess.run(docker_cmd, check=True)
    elif shutil.which("trtexec"):
        cmd = build_trtexec_command(
            onnx_path=onnx_file,
            engine_path=engine_file,
            fp16=fp16,
            min_seq_len=min_seq_len,
            opt_seq_len=opt_seq_len,
            max_seq_len=max_seq_len,
            workspace_mib=workspace_mib,
        )
        subprocess.run(cmd, check=True)
    else:
        method = "tensorrt-python-api"
        _build_via_python_trt(
            onnx_path=onnx_file,
            engine_path=engine_file,
            fp16=fp16,
            min_seq_len=min_seq_len,
            opt_seq_len=opt_seq_len,
            max_seq_len=max_seq_len,
            workspace_mib=workspace_mib,
        )

    report = {
        "onnx_path": str(onnx_file),
        "engine_path": str(engine_file),
        "engine_size_bytes": engine_file.stat().st_size,
        "fp16": fp16,
        "method": method,
    }
    report_path = engine_file.parent / "tensorrt_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    fire.Fire(export_to_tensorrt)


if __name__ == "__main__":
    main()
