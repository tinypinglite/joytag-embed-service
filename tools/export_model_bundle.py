"""离线裁切并导出无 PyTorch 运行时所需的 JoyTag ViT-B/16 图像编码器模型包。"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path


SPACE_ID = "joytag-vit-b16-448-v1"
SOURCE_MODEL = "fancyfeast/joytag"
IMAGE_SIZE = 448
EMBEDDING_DIM = 768
IMAGE_MEAN = [0.48145466, 0.4578275, 0.40821073]
IMAGE_STD = [0.26862954, 0.26130258, 0.27577711]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="裁去 JoyTag 末层分类头并导出静态 batch=1 图像编码器（ONNX 或 OpenVINO IR）。"
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        help="本地 fancyfeast/joytag 目录（含 model.onnx）或原始 model.onnx 文件路径。",
    )
    parser.add_argument(
        "--onnx-input",
        type=Path,
        help="已裁切导出的 image_encoder.onnx 路径（导出 OpenVINO 时可直接转换）。",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--format", choices=("onnx", "openvino"), default="onnx")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    return parser.parse_args()


def _write_bundle_config(
    output_dir: Path, *, fmt: str, precision: str, source_tensor: str
) -> None:
    metadata = {
        "space_id": SPACE_ID,
        "source_model": SOURCE_MODEL,
        "trimmed_output_tensor": source_tensor,
        "format": fmt,
        "precision": precision,
        "batch_size": 1,
        "image_size": IMAGE_SIZE,
        "embedding_dim": EMBEDDING_DIM,
        "preprocess": {
            "mode": "pad_square_white",
            "pad_color_rgb": [255, 255, 255],
            "interpolation": "bicubic",
            "rescale": 1.0 / 255.0,
            "mean": IMAGE_MEAN,
            "std": IMAGE_STD,
        },
    }
    (output_dir / "config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _resolve_source_onnx(model_path: Path) -> Path:
    if model_path.is_file():
        return model_path
    candidate = model_path / "model.onnx"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"未找到原始 JoyTag ONNX 文件: {candidate}")


def _rename_tensor(graph, old_name: str, new_name: str) -> None:
    if old_name == new_name:
        return
    for tensor in list(graph.input) + list(graph.output) + list(graph.value_info):
        if tensor.name == old_name:
            tensor.name = new_name
    for node in graph.node:
        for index, name in enumerate(node.input):
            if name == old_name:
                node.input[index] = new_name
        for index, name in enumerate(node.output):
            if name == old_name:
                node.output[index] = new_name


def _freeze_batch_dim_to_one(model) -> None:
    graph = model.graph
    batch_dim = graph.input[0].type.tensor_type.shape.dim[0]
    batch_symbol = batch_dim.dim_param or None
    batch_dim.ClearField("dim_param")
    batch_dim.dim_value = 1

    # 将输入与输出中的动态 batch 维度固定为 1，消除静态 batch=1 推理时的动态 shape 开销。
    for tensor in list(graph.output):
        dims = tensor.type.tensor_type.shape.dim
        if dims:
            dims[0].ClearField("dim_param")
            dims[0].dim_value = 1
            if len(dims) > 1 and dims[1].dim_value == 0:
                dims[1].ClearField("dim_param")
                dims[1].dim_value = EMBEDDING_DIM

    if batch_symbol is not None:
        for value_info in graph.value_info:
            for dim in value_info.type.tensor_type.shape.dim:
                if dim.dim_param == batch_symbol:
                    dim.ClearField("dim_param")
                    dim.dim_value = 1


def _export_trimmed_onnx(model_path: Path, output_onnx: Path) -> str:
    import onnx
    from onnx import shape_inference, utils

    source_onnx = _resolve_source_onnx(model_path)
    raw_model = onnx.load(str(source_onnx), load_external_data=False)
    graph = raw_model.graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise RuntimeError(
            f"原始 JoyTag ONNX 输入/输出数量异常: inputs={len(graph.input)}, outputs={len(graph.output)}"
        )

    input_name = graph.input[0].name
    final_output_name = graph.output[0].name
    head_node = next(
        (node for node in graph.node if final_output_name in node.output),
        None,
    )
    if head_node is None or head_node.op_type != "Gemm":
        raise RuntimeError(
            f"未找到预期的末层分类 Gemm 节点，实际输出节点为: {head_node.op_type if head_node else None}"
        )
    penultimate_name = head_node.input[0]

    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp_dir:
        extracted_path = Path(temp_dir) / "extracted.onnx"
        # 从原计算图截断至分类头上一层，同时自动移除分类头权重与偏置。
        utils.extract_model(
            str(source_onnx),
            str(extracted_path),
            [input_name],
            [penultimate_name],
            check_model=False,
        )
        trimmed = onnx.load(str(extracted_path))

    _rename_tensor(trimmed.graph, input_name, "pixel_values")
    _rename_tensor(trimmed.graph, penultimate_name, "embeddings")
    del trimmed.graph.value_info[:]
    _freeze_batch_dim_to_one(trimmed)
    trimmed = shape_inference.infer_shapes(trimmed)

    out_dims = [dim.dim_value for dim in trimmed.graph.output[0].type.tensor_type.shape.dim]
    if out_dims != [1, EMBEDDING_DIM]:
        raise RuntimeError(f"裁切后输出维度异常: {out_dims}，期望 [1, {EMBEDDING_DIM}]")

    onnx.checker.check_model(trimmed)
    onnx.save(trimmed, str(output_onnx))
    return penultimate_name


def _convert_onnx_to_openvino(
    onnx_path: Path, output_dir: Path, *, precision: str
) -> None:
    import openvino as ov

    output_dir.mkdir(parents=True, exist_ok=True)
    ov_model = ov.convert_model(
        str(onnx_path),
        input=[("pixel_values", [1, 3, IMAGE_SIZE, IMAGE_SIZE])],
    )
    ov.save_model(
        ov_model,
        str(output_dir / "image_encoder.xml"),
        compress_to_fp16=(precision == "fp16"),
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.format == "onnx":
        if args.precision != "fp32":
            raise ValueError("JoyTag ONNX 导出仅支持 fp32 以避免 ViT-B/16 半精度漂移")
        if args.model_path is None:
            raise ValueError("导出 ONNX 格式时必须提供 --model-path")
        penultimate_name = _export_trimmed_onnx(
            args.model_path,
            args.output_dir / "image_encoder.onnx",
        )
        _write_bundle_config(
            args.output_dir,
            fmt="onnx",
            precision=args.precision,
            source_tensor=penultimate_name,
        )
        return

    source_tensor = "/ReduceMean_output_0"
    if args.onnx_input is not None:
        _convert_onnx_to_openvino(
            args.onnx_input, args.output_dir, precision=args.precision
        )
    else:
        if args.model_path is None:
            raise ValueError("导出 OpenVINO 格式时必须提供 --onnx-input 或 --model-path")
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_onnx = Path(temp_dir) / "image_encoder.onnx"
            source_tensor = _export_trimmed_onnx(args.model_path, temp_onnx)
            _convert_onnx_to_openvino(
                temp_onnx, args.output_dir, precision=args.precision
            )
    _write_bundle_config(
        args.output_dir,
        fmt="openvino",
        precision=args.precision,
        source_tensor=source_tensor,
    )


if __name__ == "__main__":
    main()
