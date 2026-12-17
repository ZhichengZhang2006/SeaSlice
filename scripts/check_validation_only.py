"""Smoke test with synthetic inputs and no test split available."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import train


class TinyPairs:
    def __init__(self, folder, gt, **kwargs):
        self.pairs = [(None, None, "synthetic.png"), (None, None, "648_img_.png")]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return torch.rand(3, 64, 64), torch.rand(3, 64, 64), self.pairs[idx][2]


def check(model="v16_e"):
    torch.set_num_threads(2)
    with TemporaryDirectory(dir="outputs") as out:
        argv = ["train.py", "--model", model, "--dataset", "uieb", "--epochs", "1",
                "--size", "64", "--eval_size", "64", "--batch_size", "2", "--out_dir", out,
                "--validation_only", "--audit_val"]
        splits = {"uieb": {"train": ("train", "gt"), "val": ("val", "gt")}}
        with patch.object(sys, "argv", argv), patch.object(train, "PAIRED_SPLITS", splits), \
             patch.object(train, "PairedDataset", TinyPairs), patch.object(torch.cuda, "is_available", return_value=False), \
             patch.object(train, "evaluate_paired_exact", side_effect=AssertionError("test evaluation")):
            train.main()
        marker = json.loads((Path(out) / "VALIDATED.json").read_text())
        assert marker["retained_val"] == 1 and marker["audit_epoch"] == 1
        assert not (Path(out) / "DONE.json").exists()


if __name__ == "__main__":
    for name in sys.argv[1:] or ("v16_e", "v18_e", "v18_p"):
        check(name)
