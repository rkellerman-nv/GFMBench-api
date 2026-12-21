# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# This module does not embed third-party data download URLs.
"""Factory turning a supervised task class into its unsupervised flavor as a real task class.

The returned class takes ``(root_data_dir_path, task_config)`` like any registered task, so it can
go straight into ``TASK_REGISTRY``. Adapter choice:

  strand_tasks / C5, C6            -> UnsupervisedStrandTask   (reverse-complement shift)
  pair_tasks / C1                  -> UnsupervisedPairTask     (window-pair similarity)
  other variant-effect tasks       -> UnsupervisedVariantTask  (zero-shot LLR / embedding distance)
  other single-sequence tasks      -> UnsupervisedSequenceTask (clustering and label-free structure)

Regression and multi-sequence tasks other than the above are not supported.
"""
from typing import Any, Dict, Optional, Type

from gfmbench_api.tasks.base.base_gfm_supervised_single_seq_task import BaseGFMSupervisedSingleSeqTask
from gfmbench_api.tasks.base.base_gfm_supervised_variant_effect_task import BaseGFMSupervisedVariantEffectTask
from gfmbench_api.tasks.concrete.c1_ctcf_loops_task import C1CtcfLoopsTask
from gfmbench_api.tasks.concrete.c5_splice_orientation_task import C5SpliceOrientationTask
from gfmbench_api.tasks.concrete.c6_rloop_strand_task import C6RLoopStrandTask
from gfmbench_api.tasks.concrete.unsupervised_orientation_tasks import UnsupervisedPairTask, UnsupervisedStrandTask
from gfmbench_api.tasks.concrete.unsupervised_sequence_task import UnsupervisedSequenceTask
from gfmbench_api.tasks.concrete.unsupervised_variant_task import UnsupervisedVariantTask

STRAND_TASKS = (C5SpliceOrientationTask, C6RLoopStrandTask)
PAIR_TASKS = (C1CtcfLoopsTask,)


def adapter_for(supervised_cls: Type) -> Type:
    """The unsupervised adapter class for ``supervised_cls``."""
    if issubclass(supervised_cls, STRAND_TASKS):
        return UnsupervisedStrandTask
    if issubclass(supervised_cls, PAIR_TASKS):
        return UnsupervisedPairTask
    if issubclass(supervised_cls, BaseGFMSupervisedVariantEffectTask):
        return UnsupervisedVariantTask
    if issubclass(supervised_cls, BaseGFMSupervisedSingleSeqTask):
        return UnsupervisedSequenceTask
    raise TypeError(f"No unsupervised flavor for {supervised_cls.__name__}")


def make_unsupervised(supervised_cls: Type) -> Type:
    """A task class ``(root_data_dir_path, task_config)`` wrapping ``supervised_cls`` unsupervised."""
    adapter = adapter_for(supervised_cls)

    def __init__(self, root_data_dir_path: str, task_config: Optional[Dict[str, Any]] = None) -> None:
        adapter.__init__(self, supervised_cls, root_data_dir_path, task_config)

    return type(supervised_cls.__name__ + "Unsupervised", (adapter,), {"__init__": __init__})
