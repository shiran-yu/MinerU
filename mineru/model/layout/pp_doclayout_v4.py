# Copyright (c) Opendatalab. All rights reserved.
"""复用 Transformers 的官方 PP-DocLayoutV4，保留 MinerU 的预处理和版面后处理。"""

import argparse
import contextvars
import json
import sys
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from loguru import logger
from PIL import Image
from tqdm import tqdm
from transformers import PPDocLayoutV4ForObjectDetection

from ..ocr.batching import prepare_batches
from ..runtime.execution import basic_model_lock
from .pp_doclayout_v4_base import (
    DEFAULT_CLASS_THRESHOLDS,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_RESCALE_FACTOR,
    PP_DOCLAYOUT_V4_LABELS,
    LayoutPagePrediction,
    PPDocLayoutV4PostProcessor,
    load_preprocess_config,
    preprocess_layout_image,
)
from .pp_doclayout_v4_coreml import (
    CoreMLLayoutEncoderRunner,
    coreml_ane_layout_enabled,
    prepare_layout_coreml_encoder,
    run_layout_decoder_tail,
    strip_unused_encoder_modules,
)
from .reading_order import decode_layout

_MPS_SAFETENSORS_INIT_LOCK = Lock()


def _warm_mps_safetensors(model_dir: str) -> None:
    """在并行加载前只读取一个权重元素，初始化 safetensors 首次访问 MPS 所需的状态。"""
    if sys.platform != "darwin":
        return

    import safetensors

    # 多个线程同时首次读取 MPS 权重时，DLPack 探测可能导致 OnceLock 与 GIL 死锁（safetensors/safetensors#1051）。
    if not safetensors.__version__.startswith("0.8."):
        return
    directory = Path(model_dir)
    checkpoint = directory / "model.safetensors"
    if not checkpoint.is_file():
        checkpoint = next(iter(sorted(directory.glob("model-*-of-*.safetensors"))), None)
        if checkpoint is None:
            return
    with (
        _MPS_SAFETENSORS_INIT_LOCK,
        safetensors.safe_open(checkpoint, framework="pt", device="mps", backend="pread") as weights,
    ):
        for key in weights.keys():
            view = weights.get_slice(key)
            shape = view.get_shape()
            if view.get_dtype() == "F32" and shape and all(shape):
                view[tuple(slice(0, 1) for _ in shape)]
                break


class PPDocLayoutV4LayoutModel(PPDocLayoutV4PostProcessor):
    _ane_encoder: Optional[CoreMLLayoutEncoderRunner] = None
    _manages_basic_lock: bool = False

    def __init__(
        self,
        weight: str,
        device: Optional[str] = "cuda",
        imgsz: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
        use_paddlex_filter_boxes: bool = True,
    ) -> None:
        """加载模型及其阅读顺序配置，最终输出另按共享准入阈值筛选。"""
        self.device = device or "cpu"
        self.use_paddlex_filter_boxes = use_paddlex_filter_boxes
        self.model_dir = weight
        self.preprocess_config = load_preprocess_config(self.model_dir)
        size = self.preprocess_config.get("size", {})
        self.imgsz = (
            int(size.get("width", imgsz[0])),
            int(size.get("height", imgsz[1])),
        )
        self.rescale_factor = float(self.preprocess_config.get("rescale_factor", DEFAULT_RESCALE_FACTOR))
        self._ane_encoder: Optional[CoreMLLayoutEncoderRunner] = None
        self._manages_basic_lock = False

        use_coreml = (
            coreml_ane_layout_enabled(self.device)
            and self.imgsz[0] % 32 == 0
            and self.imgsz[1] % 32 == 0
        )
        if use_coreml:
            self.model = PPDocLayoutV4ForObjectDetection.from_pretrained(
                self.model_dir,
                device_map={"": "cpu"},
                dtype=torch.float32,
                local_files_only=True,
                use_safetensors=True,
                use_kernels=False,
            ).eval()
            try:
                artifact = prepare_layout_coreml_encoder(self.model_dir, self.model, imgsz=self.imgsz)
                runner = CoreMLLayoutEncoderRunner(artifact)
                # 执行一次 batch=1 空输入自检，确保导出包可在当前系统与 ANE 上实际推理，否则回退 PyTorch。
                runner.predict(np.zeros((1, 3, self.imgsz[1], self.imgsz[0]), dtype=np.float32))
                self._ane_encoder = runner
            except Exception as exc:
                logger.warning("Core ML ANE Layout encoder unavailable, falling back to PyTorch {}: {}", self.device, exc)
                self._ane_encoder = None
            if self._ane_encoder is not None:
                strip_unused_encoder_modules(self.model)
                self._manages_basic_lock = True
                logger.info(
                    "PP-DocLayoutV4 Core ML ANE encoder enabled (cache={}, decoder={})",
                    Path(self._ane_encoder.artifact.path).name,
                    self.device,
                )
            self.model.to(self.device)
        else:
            if torch.device(self.device).type == "mps":
                _warm_mps_safetensors(self.model_dir)
            self.model = PPDocLayoutV4ForObjectDetection.from_pretrained(
                self.model_dir,
                device_map={"": self.device},
                dtype=torch.float32,
                local_files_only=True,
                use_safetensors=True,
                use_kernels=False,
            ).eval()
        self.config = self.model.config
        if [self.config.id2label[i] for i in range(len(self.config.id2label))] != list(PP_DOCLAYOUT_V4_LABELS):
            raise ValueError("Unexpected PP-DocLayoutV4 label mapping")

    def _preprocess_single_image(self, image: Union[np.ndarray, Image.Image]) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """复用共享布局预处理，将 CHW 像素作为 Torch 张量返回。"""
        pixels, original_size = preprocess_layout_image(image, self.imgsz, self.rescale_factor)
        return torch.from_numpy(pixels), original_size

    @staticmethod
    def _post_process_object_detection(outputs: Any, target_sizes: Sequence[Tuple[int, int]]) -> list[dict[str, np.ndarray]]:
        """V4 输出归一化中心与四个角点偏移，按查询编号关联两个顺序头。"""
        logits = outputs.logits
        pred = outputs.pred_boxes
        batch, queries, classes = logits.shape
        if batch != len(target_sizes) or pred.shape != (batch, queries, 10):
            raise ValueError("PP-DocLayoutV4 output geometry does not match input")
        scores, idx = torch.topk(logits.sigmoid().flatten(1), queries, dim=-1)
        labels = idx % classes
        ids = idx // classes
        xy = pred[..., None, :2] + (pred[..., 2:].reshape(batch, queries, 4, 2) - 0.5)
        xy = xy.gather(1, ids[..., None, None].expand(-1, -1, 4, 2))
        xy = xy * xy.new_tensor([(width, height) for height, width in target_sizes])[:, None, None, :]
        tensors = (labels, scores, xy, ids, outputs.relative_order_logits, outputs.successor_order_logits)
        arrays = [value.detach().cpu().numpy() for value in tensors]
        raw_warp = getattr(outputs, "warp_params", None)
        predictions = [
            decode_layout(*page, DEFAULT_CLASS_THRESHOLDS, retain_candidates=raw_warp is not None)
            for page in zip(*arrays, strict=True)
        ]
        if raw_warp is not None:
            warp = raw_warp.detach().cpu().numpy()
            if warp.shape != (batch, 5):
                raise ValueError("Invalid PP-DocLayoutV4 warp_params")
            for page, prediction in enumerate(predictions):
                prediction["warp_params"] = warp[page]
        return predictions

    def predict(
        self,
        image: Union[np.ndarray, Image.Image],
        use_paddlex_filter_boxes: Optional[bool] = None,
    ) -> List[Dict]:
        """通过相同批处理路径推理单页。"""
        return self.batch_predict(
            [image],
            batch_size=1,
            use_paddlex_filter_boxes=use_paddlex_filter_boxes,
        )[0]

    def batch_predict(
        self,
        images: List[Union[np.ndarray, Image.Image]],
        batch_size: int = 1,
        use_paddlex_filter_boxes: Optional[bool] = None,
    ) -> List[List[Dict]]:
        """保持批量接口只返回后处理后的版面框。"""
        if self._ane_encoder is not None:
            return [
                page.boxes
                for page in self._batch_predict_coreml(
                    images,
                    batch_size=batch_size,
                    use_paddlex_filter_boxes=use_paddlex_filter_boxes,
                    include_warp=False,
                )
            ]
        return [page.boxes for page in self.batch_predict_with_geometry(images, batch_size, use_paddlex_filter_boxes)]

    def _batch_predict_coreml(
        self,
        images: List[Union[np.ndarray, Image.Image]],
        *,
        batch_size: int,
        use_paddlex_filter_boxes: Optional[bool],
        include_warp: bool,
    ) -> List[LayoutPagePrediction]:
        """以独立 ANE 线程预取 PIL 缩放与 Backbone+Encoder，与主线程 MPS FP32 Decoder 流水重叠。"""
        if len(images) == 0:
            return []
        assert self._ane_encoder is not None
        ane_encoder = self._ane_encoder
        use_filter = self.use_paddlex_filter_boxes if use_paddlex_filter_boxes is None else use_paddlex_filter_boxes
        chunks = [images[start : start + batch_size] for start in range(0, len(images), batch_size)]
        caller_ctx = contextvars.copy_context()

        def _prepare_and_encode(
            batch_images: List[Union[np.ndarray, Image.Image]],
        ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], list[tuple[int, int]]]:
            pixel_list: list[np.ndarray] = []
            target_sizes: list[tuple[int, int]] = []
            for image in batch_images:
                pixels, original_size = preprocess_layout_image(image, self.imgsz, self.rescale_factor)
                pixel_list.append(pixels)
                target_sizes.append(original_size)
            batch_np = np.stack(pixel_list, axis=0)
            with basic_model_lock("ane_layout"):
                enc_outputs = ane_encoder.predict(batch_np)
            return enc_outputs, target_sizes

        def _prepare_in_context(
            batch_images: List[Union[np.ndarray, Image.Image]],
        ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], list[tuple[int, int]]]:
            return caller_ctx.copy().run(_prepare_and_encode, batch_images)

        results: List[LayoutPagePrediction] = []
        prepared = prepare_batches(chunks, _prepare_in_context, prefetch=len(chunks) >= 2)
        try:
            with torch.no_grad():
                with tqdm(total=len(images), desc="Layout Predict") as pbar:
                    for enc_outputs, target_sizes in prepared:
                        with basic_model_lock("layout"):
                            outputs = run_layout_decoder_tail(
                                self.model,
                                enc_outputs,
                                self.device,
                                include_warp=include_warp,
                            )
                            predictions = self._post_process_object_detection(outputs, target_sizes)
                        for prediction, image_size in zip(predictions, target_sizes, strict=True):
                            results.append(
                                self._build_page_prediction(prediction, image_size, use_paddlex_filter_boxes=use_filter)
                            )
                        pbar.update(len(target_sizes))
        finally:
            prepared.close()
        return results

    def batch_predict_with_geometry(
        self,
        images: List[Union[np.ndarray, Image.Image]],
        batch_size: int = 1,
        use_paddlex_filter_boxes: Optional[bool] = None,
    ) -> List[LayoutPagePrediction]:
        """按调用方批大小推理页面，逐页解码并应用版面过滤。"""
        if self._ane_encoder is not None:
            return self._batch_predict_coreml(
                images,
                batch_size=batch_size,
                use_paddlex_filter_boxes=use_paddlex_filter_boxes,
                include_warp=True,
            )
        if len(images) == 0:
            return []

        use_filter = self.use_paddlex_filter_boxes if use_paddlex_filter_boxes is None else use_paddlex_filter_boxes
        results: List[LayoutPagePrediction] = []
        with torch.no_grad():
            with tqdm(total=len(images), desc="Layout Predict") as pbar:
                for start in range(0, len(images), batch_size):
                    batch_images = images[start : start + batch_size]
                    pixel_values_list = []
                    target_sizes = []
                    for image in batch_images:
                        pixel_values, target_size = self._preprocess_single_image(image)
                        pixel_values_list.append(pixel_values)
                        target_sizes.append(target_size)

                    batch_tensor = torch.stack(pixel_values_list, dim=0).to(self.device)
                    outputs = self.model(pixel_values=batch_tensor)
                    predictions = self._post_process_object_detection(outputs, target_sizes)
                    for prediction, image_size in zip(predictions, target_sizes, strict=True):
                        results.append(self._build_page_prediction(prediction, image_size, use_paddlex_filter_boxes=use_filter))
                    pbar.update(len(batch_images))
        return results


__all__ = ["PPDocLayoutV4LayoutModel"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PP-DocLayoutV4 local inference smoke test")
    parser.add_argument("image", nargs="?", help="Path to an input image. If omitted, only model loading is tested.")
    parser.add_argument("--model", default=None, help="Model name or path.")
    parser.add_argument("--device", default=None, help="Runtime device, e.g. cpu/mps/cuda.")
    parser.add_argument("--output", default=None, help="Optional path to save the visualization image.")
    parser.add_argument("--no-show", action="store_true", help="Do not open the visualization window.")
    args = parser.parse_args()

    if args.device is None:
        from ..runtime.device import get_device

        args.device = get_device()

    if args.model is None:
        from ..registry import MINERU_4_MODELS_TORCH

        args.model = str(MINERU_4_MODELS_TORCH.pp_doclayout_v4.ensure())

    model = PPDocLayoutV4LayoutModel(
        weight=args.model,
        device=args.device,
    )
    print(f"model loaded on {model.device}")

    if args.image:
        with Image.open(args.image) as img:
            results = model.predict(img)
            print(json.dumps(results, ensure_ascii=False, indent=2))
            vis_img = model.visualize(img, results)
            if args.output:
                vis_img.save(args.output)
            if not args.no_show:
                vis_img.show()
