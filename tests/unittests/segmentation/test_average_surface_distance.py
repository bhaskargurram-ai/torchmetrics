# Copyright The Lightning team.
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
import math
from functools import partial
from typing import Any

import pytest
import torch
from monai.metrics.surface_distance import compute_average_surface_distance as monai_average_surface_distance

from torchmetrics.functional.segmentation.average_surface_distance import average_surface_distance
from torchmetrics.segmentation.average_surface_distance import AverageSurfaceDistance
from unittests import NUM_BATCHES, _Input
from unittests._helpers import seed_all
from unittests._helpers.testers import MetricTester

seed_all(42)
BATCH_SIZE = 4  # use smaller than normal batch size to reduce test time
NUM_CLASSES = 3  # use smaller than normal class size to reduce test time


def _random_masks(*shape: int) -> torch.Tensor:
    """Random blob-like binary 2D or 3D masks, so that the distances are not all one or two pixels."""
    spatial = len(shape) - 3
    pool = torch.nn.functional.avg_pool2d if spatial == 2 else torch.nn.functional.avg_pool3d
    noise = torch.rand(math.prod(shape[:3]), 1, *shape[3:])
    smooth = pool(noise, kernel_size=5, stride=1, padding=2, count_include_pad=False)
    return (smooth > 0.5).long().reshape(shape)


_inputs1 = _Input(
    preds=_random_masks(NUM_BATCHES, BATCH_SIZE, NUM_CLASSES, 32, 24),
    target=_random_masks(NUM_BATCHES, BATCH_SIZE, NUM_CLASSES, 32, 24),
)
_inputs2 = _Input(
    preds=torch.randint(0, NUM_CLASSES, (NUM_BATCHES, BATCH_SIZE, 32, 32)),
    target=torch.randint(0, NUM_CLASSES, (NUM_BATCHES, BATCH_SIZE, 32, 32)),
)
_inputs3 = _Input(
    preds=torch.randint(0, NUM_CLASSES, (NUM_BATCHES, BATCH_SIZE, 16, 16)),
    target=torch.randint(0, 2, (NUM_BATCHES, BATCH_SIZE, NUM_CLASSES, 16, 16)),
)
_inputs_3d = _Input(
    preds=_random_masks(NUM_BATCHES, BATCH_SIZE, NUM_CLASSES, 14, 12, 10),
    target=_random_masks(NUM_BATCHES, BATCH_SIZE, NUM_CLASSES, 14, 12, 10),
)


def reference_metric(preds, target, input_format, reduce, directed, **kwargs: Any):
    """Reference implementation of metric."""
    if input_format == "index":
        preds = torch.nn.functional.one_hot(preds, num_classes=NUM_CLASSES).movedim(-1, 1)
        target = torch.nn.functional.one_hot(target, num_classes=NUM_CLASSES).movedim(-1, 1)
    elif input_format == "mixed":
        preds = torch.nn.functional.one_hot(preds, num_classes=NUM_CLASSES).movedim(-1, 1)
    score = monai_average_surface_distance(preds, target, symmetric=not directed, **kwargs)
    return score.mean() if reduce else score


@pytest.mark.parametrize(
    ("inputs", "input_format", "spacing"),
    [
        (_inputs1, "one-hot", None),
        (_inputs1, "one-hot", [0.5, 2.0]),
        (_inputs2, "index", None),
        (_inputs3, "mixed", None),
        (_inputs_3d, "one-hot", None),
        (_inputs_3d, "one-hot", [1.0, 2.0, 0.5]),
    ],
)
@pytest.mark.parametrize("distance_metric", ["euclidean", "chessboard", "taxicab"])
@pytest.mark.parametrize("directed", [True, False])
class TestAverageSurfaceDistance(MetricTester):
    """Test class for `AverageSurfaceDistance` metric."""

    atol = 1e-5

    @pytest.mark.parametrize("ddp", [pytest.param(True, marks=pytest.mark.DDP), False])
    def test_average_surface_distance_class(self, inputs, input_format, spacing, distance_metric, directed, ddp):
        """Test class implementation of metric."""
        if spacing is not None and distance_metric != "euclidean":
            pytest.skip("Spacing is only supported for Euclidean distance metric in the reference.")
        preds, target = inputs
        self.run_class_metric_test(
            ddp=ddp,
            preds=preds,
            target=target,
            metric_class=AverageSurfaceDistance,
            reference_metric=partial(
                reference_metric,
                input_format=input_format,
                distance_metric=distance_metric,
                directed=directed,
                spacing=spacing,
                reduce=True,
            ),
            metric_args={
                "num_classes": NUM_CLASSES,
                "distance_metric": distance_metric,
                "directed": directed,
                "spacing": spacing,
                "input_format": input_format,
            },
        )

    def test_average_surface_distance_functional(self, inputs, input_format, spacing, distance_metric, directed):
        """Test functional implementation of metric."""
        if spacing is not None and distance_metric != "euclidean":
            pytest.skip("Spacing is only supported for Euclidean distance metric in the reference.")
        preds, target = inputs
        self.run_functional_metric_test(
            preds=preds,
            target=target,
            metric_functional=average_surface_distance,
            reference_metric=partial(
                reference_metric,
                input_format=input_format,
                distance_metric=distance_metric,
                directed=directed,
                spacing=spacing,
                reduce=False,
            ),
            metric_args={
                "num_classes": NUM_CLASSES,
                "distance_metric": distance_metric,
                "directed": directed,
                "spacing": spacing,
                "input_format": input_format,
            },
        )


def test_average_surface_distance_hand_computed():
    """Check a case small enough to compute by hand: a 3x3 square against the same square shifted by one column."""
    preds = torch.zeros(1, 1, 7, 7, dtype=torch.long)
    target = torch.zeros(1, 1, 7, 7, dtype=torch.long)
    preds[0, 0, 2:5, 1:4] = 1
    target[0, 0, 2:5, 2:5] = 1
    # each mask has 8 edge pixels, and in both directions 4 of them lie on the other edge and 4 are one pixel away
    result = average_surface_distance(preds, target, num_classes=1, include_background=True)
    assert torch.allclose(result, torch.tensor([[4 / 8]]))
    # with a column spacing of 2, three of those four are 2 away and one (the centre of the other square) stays 1 away
    result = average_surface_distance(preds, target, num_classes=1, include_background=True, spacing=[1.0, 2.0])
    assert torch.allclose(result, torch.tensor([[7 / 8]]))
