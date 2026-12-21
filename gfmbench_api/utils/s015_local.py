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

"""Loaders shared by the S-015 tasks (C1, C5, C6, DeepHF, Lindel).

The arrays are produced by ``gfmbench_data/s015_data_prep`` (``run_all.sh``). Each task reads
``<root_data_dir_path>/<task_name>/<task_name>.npz``; copy or symlink the npz built there into that place.
"""
import os
from typing import Optional, Tuple

import numpy as np

from gfmbench_api.utils.preprocutils import truncate_sequence_from_ends
from gfmbench_api.utils.sampling_utils import diverse_sample_indices

_BASES = np.frombuffer(b"ACGT", dtype=np.uint8)


def load_npz(root_data_dir_path: str, task_name: str, keys=None) -> dict:
    """Read ``<root>/<task_name>/<task_name>.npz`` into a dict (all arrays, or only ``keys``) and close the file.

    Raises FileNotFoundError with a pointer to the build package if absent."""
    path = os.path.join(root_data_dir_path, task_name, f"{task_name}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Data for task '{task_name}' not found at {path}. These datasets are built locally: run "
            "gfmbench_data/s015_data_prep/run_all.sh and copy the resulting npz there "
            "(see that package's README for the output layout)."
        )
    with np.load(path, allow_pickle=False) as npz:
        return {k: npz[k] for k in (keys or npz.files)}


def decode_seqs(codes: np.ndarray, max_len: int) -> list:
    """uint8 codes (A=0,C=1,G=2,T=3) of shape [N, L] -> list of strings, center-truncated to ``max_len``."""
    if codes.size and (int(codes.max()) > 3 or int(codes.min()) < 0):
        raise ValueError("sequence codes must be in 0..3 (A,C,G,T)")
    strings = _BASES[codes].view(f"S{codes.shape[1]}").reshape(-1)
    return [truncate_sequence_from_ends(s.decode("ascii"), max_len) for s in strings]


def subsample(n: int, max_num_samples: Optional[int], labels=None, seed: int = 0) -> np.ndarray:
    """Indices of at most ``max_num_samples`` rows: label-diverse for class labels, else a seeded random subset."""
    if max_num_samples is None or n <= max_num_samples:
        return np.arange(n)
    if labels is not None:
        try:
            return np.sort(diverse_sample_indices(labels, max_num_samples, seed=seed))
        except ValueError:  # cap too small to keep every class: fall back to a random subset
            pass
    return np.sort(np.random.RandomState(seed).choice(n, max_num_samples, replace=False))


def group_split(groups: np.ndarray, val_frac: float = 0.1, test_frac: float = 0.2,
                seed: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic group-wise train/val/test row indices (no group spans two splits)."""
    uniq = np.unique(groups)
    perm = np.random.RandomState(seed).permutation(len(uniq))
    n_test = int(round(test_frac * len(uniq)))
    n_val = int(round(val_frac * len(uniq)))
    test_g = uniq[perm[:n_test]]
    val_g = uniq[perm[n_test:n_test + n_val]]
    is_test = np.isin(groups, test_g)
    is_val = np.isin(groups, val_g)
    return np.flatnonzero(~is_test & ~is_val), np.flatnonzero(is_val), np.flatnonzero(is_test)
