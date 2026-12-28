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

"""Tests for the PTv3 and LitePT graphs that run their convolutions on t4sparse's nodes."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import tempfile
import unittest

import numpy as np
from omegaconf import OmegaConf
import onnx
from onnx import numpy_helper
import torch

from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import (
    build_inputs,
    build_litept_seg3d_model,
    build_seg3d_model,
)
from autoware_ml.models.segmentation3d.encoders.ptv3 import ExportSparseConv
from autoware_ml.models.segmentation3d.ptv3 import PTv3Segmentation3DModel
from autoware_ml.models.segmentation3d.ptv3_base import ENCODER_GRAPH, SEG3D_HEAD_GRAPH
from autoware_ml.utils.deploy import export_to_onnx
from autoware_ml.utils.onnx_precision import OnnxPrecision, convert_onnx_precision

SPCONV_NODES = {"GetIndicePairsImplicitGemm", "ImplicitGemm"}


def build_model(export_sparse_conv: ExportSparseConv, width: int = 32) -> PTv3Segmentation3DModel:
    """A PTv3 segmentation model with one block per level that exports on one library."""
    torch.manual_seed(0)
    model = build_seg3d_model(enc_channels=(width, 2 * width)).cuda().eval()
    model.encoder.export_sparse_conv = export_sparse_conv
    model.seg3d_head.export_sparse_conv = export_sparse_conv
    return model


@unittest.skipUnless(torch.cuda.is_available(), "PTv3 export needs CUDA")
class TestT4SparseExport(unittest.TestCase):
    """The ``export_sparse_conv`` option of the encoder and the segmentation head."""

    ONNX_CFG = OmegaConf.create(
        {"opset_version": 17, "dynamo": False, "do_constant_folding": False}
    )

    def convolution_operands(self, path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
        """Read the weight and the bias of every SubMConv node of a graph."""
        graph = onnx.load(path).graph
        constants = {tensor.name: numpy_helper.to_array(tensor) for tensor in graph.initializer}
        return [
            (constants[node.input[1]], constants[node.input[6]])
            for node in graph.node
            if node.op_type == "SubMConv"
        ]

    def export_node_counts(self, model: PTv3Segmentation3DModel) -> dict[str, Counter[str]]:
        """Export every graph with the base configs' settings and count its nodes by type."""
        counts = {}
        with tempfile.TemporaryDirectory() as directory:
            for name, spec in model.build_export_specs(build_inputs(torch.device("cuda"))).items():
                path = Path(directory) / f"{name}.onnx"
                export_to_onnx(spec, self.ONNX_CFG, path)
                counts[name] = Counter(node.op_type for node in onnx.load(path).graph.node)
        return counts

    def test_graphs_hold_one_rulebook_per_level_and_one_node_per_convolution(self) -> None:
        """
        Input: a model with two encoder levels and one decoder level, one block each.
        Expected: t4sparse's nodes and none of spconv's.
        Check: the node counts of both graphs.
        """
        counts = self.export_node_counts(build_model(ExportSparseConv.T4SPARSE))
        for name, levels in ((ENCODER_GRAPH, 2), (SEG3D_HEAD_GRAPH, 1)):
            with self.subTest(graph=name):
                self.assertEqual(counts[name]["SubMRulebook"], levels)
                self.assertEqual(counts[name]["SubMConv"], levels)
                self.assertFalse(SPCONV_NODES & counts[name].keys())

    def test_litept_exports_the_convolutions_of_its_first_levels(self) -> None:
        """
        Input: a LitePT model of three levels, convolution in the first two, attention in the last.
        Expected: the attention level needs no rulebook, and the decoder has no block.
        Check: the node counts of both graphs.
        """
        model = build_litept_seg3d_model(enc_channels=(32, 64, 64)).cuda().eval()
        model.encoder.export_sparse_conv = ExportSparseConv.T4SPARSE
        model.seg3d_head.export_sparse_conv = ExportSparseConv.T4SPARSE
        counts = self.export_node_counts(model)
        self.assertEqual(counts[ENCODER_GRAPH]["SubMRulebook"], 2)
        self.assertEqual(counts[ENCODER_GRAPH]["SubMConv"], 2)
        self.assertNotIn("SubMConv", counts[SEG3D_HEAD_GRAPH])

    def test_spconv_nodes_stay_the_default(self) -> None:
        """
        Input: the same model built without the option.
        Expected: the graphs the deployed plugins of spconv read.
        Check: spconv's nodes are there and t4sparse's are not.
        """
        model = build_seg3d_model()
        self.assertEqual(model.encoder.export_sparse_conv, ExportSparseConv.SPCONV)
        self.assertEqual(model.seg3d_head.export_sparse_conv, ExportSparseConv.SPCONV)
        for counts in self.export_node_counts(build_model(ExportSparseConv.SPCONV)).values():
            self.assertLessEqual(SPCONV_NODES, counts.keys())
            self.assertNotIn("SubMConv", counts)

    def test_export_module_computes_the_same_on_both_libraries(self) -> None:
        """
        Input: two models of equal weights, one per library, run in PyTorch on one batch.
        Expected: the export copy that keeps the t4sparse layers folds the same weights.
        Check: the features of every level agree within 1e-4.
        """
        outputs = []
        for library in ExportSparseConv:
            batch = build_inputs(torch.device("cuda"))
            spec = build_model(library).build_export_specs(batch)[ENCODER_GRAPH]
            with torch.no_grad():
                outputs.append(spec.module(*spec.args))
        for candidate, reference in zip(*outputs, strict=True):
            torch.testing.assert_close(candidate, reference, rtol=1e-4, atol=1e-4)

    def test_fp16_conversion_leaves_the_biases_in_fp32(self) -> None:
        """
        Input: the encoder graph on t4sparse's nodes, converted to fp16.
        Expected: the plugin takes fp16 features and weights and an fp32 bias.
        Check: the types of the initializers, and the bias values against the fp32 graph's.
        """
        spec = build_model(ExportSparseConv.T4SPARSE).build_export_specs(
            build_inputs(torch.device("cuda"))
        )[ENCODER_GRAPH]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "encoder.onnx"
            export_to_onnx(spec, self.ONNX_CFG, path)
            before = self.convolution_operands(path)
            after = self.convolution_operands(convert_onnx_precision(path, OnnxPrecision.FP16))
        self.assertEqual(len(after), 2)
        for (_, bias), (halved_weight, kept_bias) in zip(before, after, strict=True):
            self.assertEqual(halved_weight.dtype, np.float16)
            self.assertEqual(kept_bias.dtype, np.float32)
            np.testing.assert_array_equal(kept_bias, bias)

    def test_a_width_no_kernel_takes_is_refused(self) -> None:
        """
        Input: the model with widths of 24 and 48.
        Expected: no TensorRT kernel takes them, so the export stops.
        Check: the error names the multiple of 32.
        """
        with self.assertRaisesRegex(ValueError, "multiples of 32"):
            self.export_node_counts(build_model(ExportSparseConv.T4SPARSE, width=24))
