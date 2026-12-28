# Copyright 2026 TIER IV, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the INT8 quantization of PTv3's sparse convolutions, up to the fused ONNX graph."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from omegaconf import OmegaConf
import onnx
from onnx import numpy_helper
import torch
from t4sparse.onnx import fuse_file

from autoware_ml.deployment.quantization import quantize_model as quantize_script
from autoware_ml.deployment.quantization.config import QuantizationConfig
from autoware_ml.deployment.quantization.quantize_model import quantize_model
from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import (
    build_inputs,
    build_seg3d_model,
)
from autoware_ml.models.segmentation3d.encoders.ptv3 import ExportSparseConv
from autoware_ml.models.segmentation3d.ptv3 import PTv3Segmentation3DModel
from autoware_ml.models.segmentation3d.ptv3_base import ENCODER_GRAPH
from autoware_ml.utils.deploy import export_to_onnx


@unittest.skipUnless(torch.cuda.is_available(), "PTv3 needs CUDA")
class TestQuantizeSparseConvolutions(unittest.TestCase):
    """A quantized PTv3 encoder in PyTorch and as an ONNX graph."""

    def setUp(self) -> None:
        """Build a model with one sparse convolution in each of its two encoder levels."""
        torch.manual_seed(0)
        self.model = build_seg3d_model(enc_channels=(32, 64)).cuda().eval()
        self.model.encoder.export_sparse_conv = ExportSparseConv.T4SPARSE
        self.batch = build_inputs(torch.device("cuda"))

    def _quantize(self) -> PTv3Segmentation3DModel:
        """Quantize the convolutions of the encoder, calibrated on the batch of the test."""
        with patch.object(quantize_script, "calibration_batches", return_value=[self.batch]):
            quantize_model(self.model, QuantizationConfig(modules=("encoder",)), Mock())
        return self.model

    def test_the_model_stays_close_to_its_floating_point_outputs(self) -> None:
        """
        Input: the logits before and after the quantization, in fp32 (on spconv) and under bf16
            autocast (on t4sparse).
        Expected: the rounding changes them a little, on either library.
        Check: a relative error above 0 and below 5 %.
        """
        for enabled in (False, True):
            with (
                self.subTest(autocast=enabled),
                torch.no_grad(),
                torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled),
            ):
                self.setUp()
                reference = self.model(self.batch).segmentation3d_head_outputs.logits.float()
                logits = self._quantize()(self.batch).segmentation3d_head_outputs.logits.float()
                error = (logits - reference).norm() / reference.norm()
                self.assertGreater(error.item(), 0.0)
                self.assertLess(error.item(), 0.05)

    def test_the_fused_graph_holds_int8_convolutions(self) -> None:
        """
        Input: the encoder graph of the quantized model, after t4sparse.onnx.fuse_file.
        Expected: each SubMConv node reads int8 weights and carries one scale for its input and
            one per output channel for its weight, and no DequantizeLinear is left.
        Check: the weights, the scales and the node types.
        """
        spec = self._quantize().build_export_specs(self.batch)[ENCODER_GRAPH]
        onnx_cfg = OmegaConf.create(
            {"opset_version": 17, "dynamo": False, "do_constant_folding": False}
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "encoder.onnx"
            export_to_onnx(spec, onnx_cfg, path)
            graph = onnx.load(fuse_file(path)).graph
        self.assertNotIn("DequantizeLinear", {node.op_type for node in graph.node})
        constants = {tensor.name: tensor for tensor in graph.initializer}
        convolutions = [node for node in graph.node if node.op_type == "SubMConv"]
        self.assertEqual(len(convolutions), 2)
        for node, channels in zip(convolutions, (32, 64), strict=True):
            scales = {a.name: len(a.floats) for a in node.attribute if a.name.endswith("scale")}
            self.assertEqual(numpy_helper.to_array(constants[node.input[1]]).dtype, np.int8)
            self.assertEqual((scales["input_scale"], scales["weight_scale"]), (1, channels))

    def test_the_export_on_spconv_is_refused(self) -> None:
        """
        Input: the quantized model with the default export library.
        Expected: spconv's nodes carry no scales, so the export stops instead of dropping them.
        Check: the error names the option.
        """
        self.model.encoder.export_sparse_conv = ExportSparseConv.SPCONV
        with self.assertRaisesRegex(ValueError, "export_sparse_conv=t4sparse"):
            self._quantize().build_export_specs(self.batch)
