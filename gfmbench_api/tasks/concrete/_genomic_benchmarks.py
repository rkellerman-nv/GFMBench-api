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
# - https://github.com/ML-Bioinfo-CEITEC/genomic_benchmarks — Apache-2.0 (Grešová et al. 2023, BMC Genomics)
# - https://huggingface.co/datasets/katarinagresova/Genomic_Benchmarks_human_enhancers_cohn (and the eight sibling
#   ``katarinagresova/Genomic_Benchmarks_*`` repositories; sequence-level mirrors by the benchmark's first author,
#   pinned to immutable commit hashes and verified by SHA-256 below) — Apache-2.0 (same terms as the source repository)
"""Shared implementation of the Genomic Benchmarks (Grešova et al. 2023) single-sequence tasks.

Each benchmark ships its official train/test split (no validation split). The upstream repository
stores only genomic coordinates; this module reads the sequence-level parquet mirrors (columns ``seq`` and
``label``) and verifies them by SHA-256. Label meaning, as checked against the data (see each task):
binary enhancer/promoter/OCR tasks have negative=0, positive=1; human_ensembl_regulatory has
promoter=0, enhancer=1, ocr=2; demo_coding_vs_intergenomic_seqs has coding=0, intergenomic=1;
demo_human_or_worm has worm=0, human=1.
"""
import logging
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from gfmbench_api.tasks.base.base_gfm_supervised_single_seq_task import BaseGFMSupervisedSingleSeqTask
from gfmbench_api.utils.fileutils import ensure_verified_download
from gfmbench_api.utils.preprocutils import truncate_sequence_from_ends
from gfmbench_api.utils.sampling_utils import diverse_sample_dataframe

GB_HF_URL = "https://huggingface.co/datasets/katarinagresova/Genomic_Benchmarks_{name}/resolve/{revision}/{path}"

# name -> (HF commit, {split: (repo-relative parquet path, sha256)})
GB_SOURCES: Dict[str, Tuple[str, Dict[str, Tuple[str, str]]]] = {
    "demo_coding_vs_intergenomic_seqs": (
        "85458172cab6cffad46cb172e64ca94780506ed6",
        {
            "train": ("data/train-00000-of-00001-f67d678b4bed3eaa.parquet", "dae922332436bf74c6ffdd139e21f77fef44d10ff3f14b6db86a1b0033e7a2bb"),
            "test": ("data/test-00000-of-00001-6fccc31405110e30.parquet", "dfe13715a0227204cbae1ff6a167b2138337b749ca4f748da7c5a838a0049afe"),
        },
    ),
    "demo_human_or_worm": (
        "a4f7f76b18a38f43ff3a7d5e8299408c3c121df2",
        {
            "train": ("data/train-00000-of-00001-0d5a5f4de37ce201.parquet", "c3ed5948545c16d5f08471182e0b7e289fecb095907901ba6ffa0a9ac610aecc"),
            "test": ("data/test-00000-of-00001-1033586105338bbd.parquet", "ee721cdae8e55d1d4d01a3856f1e2fc799b3bc6baa6ecd227700ea2b25c3d930"),
        },
    ),
    "drosophila_enhancers_stark": (
        "b5fdfb2d398ebf80491832760a4c1b88ed551b42",
        {
            "train": ("data/train-00000-of-00001-83f95ffa4729e152.parquet", "eddf0c76e93a8c3c98c955b679f67d347a9040896e8fa6bb3f7f31b7195ef9ba"),
            "test": ("data/test-00000-of-00001-4f8143ca7162a96d.parquet", "0347a404f97083a0685db2d90ea88faf43405f8ca01ba1930d77332807eb4329"),
        },
    ),
    "dummy_mouse_enhancers_ensembl": (
        "d4d48371e76b0c46717592c32c183c04b19ad16b",
        {
            "train": ("data/train-00000-of-00001-6fb305ea320220c6.parquet", "c49f2d5a128fbc4d84a561a586d7f8f8984e631d7f12e2ff48129c6b176e6055"),
            "test": ("data/test-00000-of-00001-95377d6c2a06946a.parquet", "fccd3b7b77706817fc604baa5c2f72e01a0c74911aadc9074f3720e081458905"),
        },
    ),
    "human_enhancers_cohn": (
        "49ef8d0d80087ece7441096afcef0123b0781ce0",
        {
            "train": ("data/train-00000-of-00001-308a8a054210be5f.parquet", "cb77822867ab7a607c84e2d0ffa04c71b5b3f9667035b8547ef7a548fe75df36"),
            "test": ("data/test-00000-of-00001-b9d4d53093c06044.parquet", "0f1c92ae2047c4352b03374ab1945059f81b0c26c2c7e5888fda3e4dae90d002"),
        },
    ),
    "human_enhancers_ensembl": (
        "1e4a3993d89263e6496b64824cad9716c5f6643b",
        {
            "train": ("data/train-00000-of-00001-cb81734ed6488aa3.parquet", "8d1c4329c2bc7e63b52b16ba5b1d8b1d851b6e73bde25787a4b6228720e533f6"),
            "test": ("data/test-00000-of-00001-21964d4fd7a45ed3.parquet", "945c32a7b8086d0132cd685b19d794ab35169b77657bd36588d11f1ce9ddb80e"),
        },
    ),
    "human_ensembl_regulatory": (
        "8c014854d2aa093c37e2f161a241a35ece583fac",
        {
            "train": ("data/train-00000-of-00001.parquet", "6a3c08af8c57fcb6d0ecca50441a5baecb9ac5840666e65f8120af34edeee22a"),
            "test": ("data/test-00000-of-00001.parquet", "8971bc7ca134ffee3353ec1fa941ba4bf8bbeabc897e86394c4d367971acdc7c"),
        },
    ),
    "human_nontata_promoters": (
        "e0003669df0a180c8570ebe091ed91f20fa080ec",
        {
            "train": ("data/train-00000-of-00001-aeb55728756a44ae.parquet", "75e934078d6b880464c6a60f2e5ffd5b894204a11f32aac8c9607adcae625afa"),
            "test": ("data/test-00000-of-00001-d7614d9116c62f44.parquet", "baac2b635666547c56c6482d6c7dd53def995cdcc4acca367f980c82d15c9f39"),
        },
    ),
    "human_ocr_ensembl": (
        "3c07e4be6425be11073baa2daacf6c143c64e4ff",
        {
            "train": ("data/train-00000-of-00001-3ce5711c171d3e15.parquet", "27aa4fdeab853a5a514aa7f8fd963eb602abf58a54c2bbf076e58bb60475bed6"),
            "test": ("data/test-00000-of-00001-dcaf3e2a1561c12e.parquet", "7eebddf1e5a2390e82f4f1354b972adbc3ae40e35e2394cb7f95d2052640f0b9"),
        },
    ),
}


class GenomicBenchmarksTask(BaseGFMSupervisedSingleSeqTask):
    """Base class of the Genomic Benchmarks tasks: subclasses set the constants below."""

    GB_DATASET: str = ""  # key into GB_SOURCES, also the upstream dataset name
    TASK_NAME: str = ""  # registry key / data directory name (gb_ prefix)
    DEFAULT_MAX_SEQ_LEN: int = 0
    NUM_CLASSES: int = 2

    def _get_default_max_seq_len(self) -> int:
        return self.DEFAULT_MAX_SEQ_LEN

    def _get_num_labels(self) -> int:
        return 1

    def _get_num_classes(self) -> int:
        return self.NUM_CLASSES

    def get_task_name(self) -> str:
        """Return task name (identical to data directory name)."""
        return self.TASK_NAME

    def _split_path(self, split: str) -> str:
        return os.path.join(self.root_data_dir_path, self._get_task_data_dir_name(), f"{split}.parquet")

    def _ensure_data(self) -> None:
        revision, splits = GB_SOURCES[self.GB_DATASET]
        for split, (path, sha256) in splits.items():
            ensure_verified_download(
                url=GB_HF_URL.format(name=self.GB_DATASET, revision=revision, path=path),
                destination_path=self._split_path(split),
                expected_sha256=sha256,
                description=f"Genomic Benchmarks {self.GB_DATASET} {split} split",
            )

    def _load_split(self, split: str) -> list:
        df = pd.read_parquet(self._split_path(split), columns=["seq", "label"])
        if self.max_num_samples is not None:
            df = diverse_sample_dataframe(df, df["label"], self.max_num_samples)
        seqs = [truncate_sequence_from_ends(s, self.max_sequence_length) for s in df["seq"]]
        return [(s, int(l), np.array([])) for s, l in zip(seqs, df["label"].values)]

    def _create_datasets(self) -> Tuple[Optional[Dataset], Optional[Dataset], Dataset]:
        """Official train/test split; the benchmark defines no validation set."""
        if not all(os.path.isfile(self._split_path(s)) for s in ("train", "test")):
            logging.info("Downloading %s ...", self.get_task_name())
            self._ensure_data()
        return self._load_split("train"), None, self._load_split("test")

    def get_conditional_input_meta_data_frame(self) -> Optional[pd.DataFrame]:
        """Return None as this task has no conditional metadata inputs."""
        return None
