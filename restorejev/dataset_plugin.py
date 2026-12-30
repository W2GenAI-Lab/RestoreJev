"""ms-swift external dataset registration plugin for RestoreJev trajectory corpora.

Usage:
    export RESTOREJEV_DATA_DIR=/path/to/restorejev_data
    swift sft --external_plugins restorejev/dataset_plugin.py \
              --dataset restorejev_train --val_dataset restorejev_val ...
"""

from __future__ import annotations

import os
from pathlib import Path

from swift.dataset import DatasetMeta, register_dataset
from swift.dataset.preprocessor.decision import GenericDecisionPreprocessor

DATA_DIR = Path(os.environ.get("RESTOREJEV_DATA_DIR", "./data/restorejev"))

for split in ("train", "val"):
    register_dataset(
        DatasetMeta(
            dataset_name=f"restorejev_{split}",
            dataset_path=str(DATA_DIR / f"{split}.jsonl"),
            preprocess_func=GenericDecisionPreprocessor(),
        ),
        exist_ok=True,
    )
