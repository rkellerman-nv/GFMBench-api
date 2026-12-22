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

# Third-party URL notices for this file (Python packages: THIRD_PARTY_NOTICES.md):
# - https://huggingface.co/datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks_revised
#   (Nucleotide Transformer downstream tasks, revised; no license declared on the dataset card)
# - https://github.com/instadeepai/nucleotide-transformer
"""Shared implementation of the Nucleotide Transformer downstream benchmark tasks (revised suite)."""
import logging
import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from torch.utils.data import Dataset

from gfmbench_api.tasks.base.base_gfm_supervised_single_seq_task import BaseGFMSupervisedSingleSeqTask
from gfmbench_api.utils.preprocutils import truncate_sequence_from_ends
from gfmbench_api.utils.sampling_utils import diverse_sample_dataframe

NT_HF_REPO_ID = "InstaDeepAI/nucleotide_transformer_downstream_tasks_revised"
# Pinned dataset revision (commit SHA) so that results stay reproducible.
NT_HF_REVISION = "851f9946252e90c665cdb3cc3eedb78f1f26197c"


def ensure_nt_parquet(data_dir: str, hf_subdir: str, split: str) -> str:
    """Return the local path of ``<hf_subdir>/<split>.parquet``, downloading the pinned revision if missing."""
    path = os.path.join(data_dir, f"{split}.parquet")
    if not os.path.exists(path):
        logging.info("Downloading %s/%s.parquet from %s@%s", hf_subdir, split, NT_HF_REPO_ID, NT_HF_REVISION)
        cached = hf_hub_download(
            repo_id=NT_HF_REPO_ID,
            filename=f"{hf_subdir}/{split}.parquet",
            repo_type="dataset",
            revision=NT_HF_REVISION,
            local_dir=os.path.join(data_dir, ".hf"),
        )
        os.replace(cached, path)
    return path


class NtBenchmarkTask(BaseGFMSupervisedSingleSeqTask):
    """Single-sequence classification task of the Nucleotide Transformer benchmark (train/test only).

    Subclasses set TASK_NAME (also the data dir name), HF_SUBDIR (task folder in the HF dataset),
    NUM_CLASSES and SEQ_LEN (native sequence length in bp).
    """

    TASK_NAME: str = ""
    HF_SUBDIR: str = ""
    NUM_CLASSES: int = 2
    SEQ_LEN: int = 0

    def _get_default_max_seq_len(self) -> int:
        return self.SEQ_LEN

    def _get_num_labels(self) -> int:
        return 1

    def _get_num_classes(self) -> int:
        return self.NUM_CLASSES

    def get_task_name(self) -> str:
        """Return task name (identical to data directory name)."""
        return self.TASK_NAME

    def _load_split(self, data_dir: str, split: str) -> list:
        df = pd.read_parquet(ensure_nt_parquet(data_dir, self.HF_SUBDIR, split), columns=["sequence", "label"])
        if self.max_num_samples is not None:
            df = diverse_sample_dataframe(df, df["label"], self.max_num_samples)
        seqs = [truncate_sequence_from_ends(s, self.max_sequence_length) for s in df["sequence"]]
        return [(s, int(l), np.array([])) for s, l in zip(seqs, df["label"])]

    def _create_datasets(self) -> Tuple[Optional[Dataset], Optional[Dataset], Dataset]:
        """Train and test only (the benchmark has no validation split)."""
        data_dir = os.path.join(self.root_data_dir_path, self._get_task_data_dir_name())
        os.makedirs(data_dir, exist_ok=True)
        return self._load_split(data_dir, "train"), None, self._load_split(data_dir, "test")

    def get_conditional_input_meta_data_frame(self) -> Optional[pd.DataFrame]:
        """Return None as this task has no conditional metadata inputs."""
        return None
