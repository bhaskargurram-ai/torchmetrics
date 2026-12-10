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

from typing import Literal, Optional, Union

import torch
from torch import Tensor

from torchmetrics.functional.segmentation.hausdorff_distance import _hausdorff_distance_validate_args
from torchmetrics.functional.segmentation.utils import _segmentation_inputs_format, edge_surface_distance


def average_surface_distance(
    preds: Tensor,
    target: Tensor,
    num_classes: int,
    include_background: bool = False,
    distance_metric: Literal["euclidean", "chessboard", "taxicab"] = "euclidean",
    spacing: Optional[Union[Tensor, list[float]]] = None,
    directed: bool = False,
    input_format: Literal["one-hot", "index", "mixed"] = "one-hot",
) -> Tensor:
    """Calculate the `Average Surface Distance`_ for semantic segmentation.

    The surface distances are the distances from each edge pixel (or voxel) of one mask to the closest edge pixel of
    the other mask. By default (``directed=False``) the average symmetric surface distance is returned, which is the
    mean over the surface distances in both directions, from ``preds`` to ``target`` and from ``target`` to ``preds``.
    With ``directed=True`` only the distances from ``preds`` to ``target`` are averaged. These correspond to MONAI's
    ``compute_average_surface_distance`` with ``symmetric=True`` and ``symmetric=False`` respectively.

    Args:
        preds: predicted binarized segmentation map
        target: target binarized segmentation map
        num_classes: number of classes
        include_background: whether to include background class in calculation
        distance_metric: distance metric to calculate surface distance. Choose one of `"euclidean"`,
          `"chessboard"` or `"taxicab"`
        spacing: spacing between pixels along each spatial dimension. If not provided the spacing is assumed to be 1
        directed: whether to only average the distances from ``preds`` to ``target`` instead of the distances in
            both directions
        input_format: What kind of input the function receives.
            Choose between ``"one-hot"`` for one-hot encoded tensors, ``"index"`` for index tensors
            or ``"mixed"`` for one one-hot encoded and one index tensor

    Returns:
        Average surface distance for each class and batch element

    Example:
        >>> from torch import randint
        >>> from torchmetrics.functional.segmentation import average_surface_distance
        >>> preds = randint(0, 2, (4, 5, 16, 16))  # 4 samples, 5 classes, 16x16 prediction
        >>> target = randint(0, 2, (4, 5, 16, 16))  # 4 samples, 5 classes, 16x16 target
        >>> average_surface_distance(preds, target, num_classes=5)
        tensor([[0.5223, 0.5388, 0.5289, 0.5758],
                [0.5225, 0.5300, 0.6348, 0.4939],
                [0.5533, 0.5206, 0.5637, 0.5818],
                [0.6022, 0.5600, 0.5206, 0.6197]])

    """
    _hausdorff_distance_validate_args(num_classes, include_background, distance_metric, spacing, directed, input_format)

    preds, target = _segmentation_inputs_format(preds, target, include_background, num_classes, input_format)

    distances = torch.zeros(preds.shape[0], preds.shape[1], device=preds.device)
    for b in range(preds.shape[0]):
        for c in range(preds.shape[1]):
            dist = edge_surface_distance(
                preds=preds[b, c],
                target=target[b, c],
                distance_metric=distance_metric,
                spacing=spacing,
                symmetric=not directed,
            )
            distances[b, c] = dist.mean() if directed else torch.cat(dist).mean()  # type: ignore[union-attr,arg-type]
    return distances
