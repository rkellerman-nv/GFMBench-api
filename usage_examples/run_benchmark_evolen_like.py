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

"""Run the EvoLen downstream suite with the EvoLen fine-tuning protocol (arXiv:2604.08698).

What is reproduced at the training level (from the authors' public scripts and manifest):

* full fine-tuning, per-task lr / weight decay / warmup ratio / epochs, batch size 128, seed 42;
* AdamW (torch defaults), linear schedule with warmup, gradient clipping 1.0, optional fp16 per task;
* the epoch with the best validation macro-F1 is the one evaluated on the test set;
* the model is built per task with the manifest's ``model_max_length`` (in tokens) as ``max_length``;
* test MCC per task, plus Table-1 style group means (MCC x 100) written next to the report CSV.

Not reproduced (see the notes printed at start-up): the data splits are those of the GFMBench-api tasks
(Genomic Benchmarks / NT have no validation set here, so those tasks evaluate the last epoch), merged GUE
tasks (mouse, TF) use median settings of their member datasets, and the pretrained model + tokenizer need
an adapter (``--model_class pkg.module:Class`` or a ``--model`` from the run_benchmark registry).

Example::

    python usage_examples/run_benchmark_evolen_like.py --model DNABERT2 --hparam_set base-100k \\
        --root_data_dir_path /data --csv_path out/evolen_like.csv --report_algo_name my_model
"""
import argparse
import csv
import gc
import importlib
import json
import logging
import os
import sys
import time
from pathlib import Path

if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from gfmbench_api.benchmark_report import BenchmarkReport  # noqa: E402
from gfmbench_api.tasks.base.base_gfm_supervised_single_seq_task import BaseGFMSupervisedSingleSeqTask  # noqa: E402
from gfmbench_api.utils import logutils  # noqa: E402
from usage_examples.evolen_like.protocol import (  # noqa: E402
    EVOLEN_TASKS,
    available_sets,
    group_scores,
    load_hparams,
)
from usage_examples.run_benchmark import MODEL_REGISTRY, TASK_REGISTRY, get_model_class, set_seed  # noqa: E402
from usage_examples.trainers.evolen_finetuner import EvoLenFinetuner  # noqa: E402

MCC_KEY = "classification_mcc"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="EvoLen-protocol fine-tuning benchmark")
    p.add_argument("--csv_path", required=True, help="Benchmark report CSV (group means go to <csv>.groups.csv)")
    p.add_argument("--root_data_dir_path", required=True)
    p.add_argument("--report_algo_name", default="evolen_like")
    p.add_argument("--hparam_set", default="evolen-100k", choices=available_sets(),
                   help="Which published per-task settings to use (model-scale)")
    p.add_argument("--model", default=None, help=f"run_benchmark MODEL_REGISTRY key: {sorted(MODEL_REGISTRY)}")
    p.add_argument("--model_class", default=None,
                   help="Custom adapter as 'package.module:ClassName' (instead of --model)")
    p.add_argument("--model_kwargs", default="{}", help="JSON dict of extra adapter constructor kwargs")
    p.add_argument("--checkpoint_path", default=None, help="Passed to model.load_checkpoint after construction")
    p.add_argument("--tasks", nargs="*", default=None, help="Subset of EvoLen tasks (default: all 56-task suite)")
    p.add_argument("--exclude_tasks", nargs="*", default=[])
    p.add_argument("--seed", type=int, default=None, help="Override the manifest seed (42)")
    p.add_argument("--no_manifest_max_length", action="store_true",
                   help="Do not pass the manifest's token max_length to the adapter (use its default)")
    p.add_argument("--fp32", action="store_true", help="Ignore the manifest fp16 flags")
    p.add_argument("--max_num_samples", type=int, default=None, help="Subsample every split (smoke tests)")
    p.add_argument("--epochs", type=int, default=None, help="Override epochs for every task (smoke tests)")
    p.add_argument("--eval_batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=0)
    return p.parse_args(argv)


def resolve_model_class(args):
    if bool(args.model) == bool(args.model_class):
        raise ValueError("Give exactly one of --model or --model_class")
    if args.model:
        return get_model_class(args.model), dict(MODEL_REGISTRY[args.model].get("model_kwargs", {}))
    module, _, cls = args.model_class.partition(":")
    return getattr(importlib.import_module(module), cls), {}


def select_tasks(include, exclude):
    names = list(include) if include else list(EVOLEN_TASKS)
    unknown = [n for n in names if n not in EVOLEN_TASKS or n not in TASK_REGISTRY]
    if unknown:
        raise ValueError(f"Not EvoLen-suite tasks: {unknown}")
    names = [n for n in names if n not in set(exclude)]
    bad = [n for n in names if not issubclass(TASK_REGISTRY[n], BaseGFMSupervisedSingleSeqTask)]
    if bad:
        raise ValueError(f"Unsupported task type: {bad}")
    return names


def write_groups_csv(path, task_scores):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "mean_mcc_x100", "tasks_scored", "tasks_in_group", "approximate"])
        for g, r in group_scores(task_scores).items():
            w.writerow([g, "" if r["mean_mcc"] is None else f"{r['mean_mcc']:.2f}", r["n"], r["of"], r["approximate"]])


def main(argv=None):
    logutils.init_logger()
    args = parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ModelClass, registry_kwargs = resolve_model_class(args)
    model_kwargs = {**registry_kwargs, **json.loads(args.model_kwargs)}
    hparams = load_hparams(args.hparam_set)
    task_names = select_tasks(args.tasks, args.exclude_tasks)
    os.makedirs(os.path.dirname(os.path.abspath(args.csv_path)), exist_ok=True)
    report = BenchmarkReport(csv_path=args.csv_path)
    task_scores = {}

    logging.info("EvoLen-like protocol | hparam set %s | %d tasks | device %s", args.hparam_set, len(task_names), device)
    logging.info("Data splits are GFMBench-api's own; tasks without a validation set evaluate the last epoch.")

    for name in task_names:
        hp = hparams[name]
        seed = hp.seed if args.seed is None else args.seed
        epochs = hp.epochs if args.epochs is None else args.epochs
        if hp.approximate:
            logging.warning("%s merges several EvoLen datasets: using median epochs/wd/warmup of its members", name)
        start = time.perf_counter()
        set_seed(seed)
        task_config = {
            "batch_size": args.eval_batch_size,
            "num_workers": args.num_workers,
            "max_num_samples": args.max_num_samples,
            "disable_safe_model_call": False,
        }
        task = TASK_REGISTRY[name](root_data_dir_path=args.root_data_dir_path, task_config=task_config)
        attrs = task.get_task_attributes()
        logging.info("=" * 40 + f" {name}: {hp}")

        set_seed(seed)
        ctor_kwargs = dict(model_kwargs)
        if not args.no_manifest_max_length:
            ctor_kwargs["max_length"] = hp.max_length_tokens
        model = ModelClass(device=device, **ctor_kwargs)
        if args.checkpoint_path:
            model.load_checkpoint(args.checkpoint_path)

        generator = torch.Generator()
        generator.manual_seed(seed)
        train_loader = DataLoader(task.get_finetune_dataset(), batch_size=hp.batch_size, shuffle=True,
                                  num_workers=args.num_workers, generator=generator)
        val_loader = None
        if task.validation_dataset is not None:
            val_loader = DataLoader(task.validation_dataset, batch_size=args.eval_batch_size, shuffle=False,
                                    num_workers=args.num_workers)
        finetuner = EvoLenFinetuner(
            model=model,
            train_loader=train_loader,
            hidden_dim=model.get_hidden_dim(),
            num_outputs=attrs["num_classes"],
            num_epochs=epochs,
            lr=hp.lr,
            weight_decay=hp.weight_decay,
            warmup_ratio=hp.warmup_ratio,
            fp16=hp.fp16 and not args.fp32,
            classification_mode=attrs["classification_mode"],
            num_labels=attrs["num_labels"],
            num_classes=attrs["num_classes"],
            is_variant_effect_prediction=attrs["is_variant_effect_prediction"],
            cache_size=0,
            val_loader=val_loader,
            device=device,
        )
        test_model = finetuner.fine_tune()
        scores = task.eval_test_set(test_model)
        logging.info("Test scores for %s: %s (selected epoch %s)", name, scores, finetuner.best_epoch)
        report.add_scores(task.get_task_name(), args.report_algo_name, scores)
        report.save_csv()
        task_scores[name] = scores.get(MCC_KEY) if scores else None

        test_model = model = finetuner = train_loader = val_loader = task = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logging.info("Task %s elapsed: %.1fs", name, time.perf_counter() - start)

    groups_path = args.csv_path + ".groups.csv"
    write_groups_csv(groups_path, task_scores)
    for g, r in group_scores(task_scores).items():
        logging.info("%-10s MCC %s (%d/%d tasks)%s", g, "n/a" if r["mean_mcc"] is None else f"{r['mean_mcc']:.1f}",
                     r["n"], r["of"], " [approx: merged tasks]" if r["approximate"] else "")
    logging.info("Report: %s | groups: %s", args.csv_path, groups_path)


if __name__ == "__main__":
    main()
