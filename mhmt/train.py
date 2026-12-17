import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mhmt.data import content_hash, make_datasets
from mhmt.engine import choose_device, save_json, seed_everything, seed_worker, summarize, train_branch
from mhmt.models import ABLATIONS, MHMT, SPECIES

ROOT = Path(__file__).resolve().parents[1]


class TrainingBatches:
    """当末批仅有一张图像时，从倒数第二批移一张，避免尾部 BatchNorm 失效。"""

    def __init__(self, size, batch_size, seed):
        self.size = size
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return (self.size + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = torch.randperm(self.size, generator=self.generator).tolist()
        for i in range(0, self.size - self.batch_size - 1, self.batch_size):
            yield order[i:i + self.batch_size]
        yield order[-self.batch_size - 1:-2]
        yield order[-2:]


def build_loader(dataset, training, batch_size, seed, workers, device):
    common = dict(num_workers=workers, worker_init_fn=seed_worker,
                  generator=torch.Generator().manual_seed(seed), pin_memory=device.type == "cuda")
    if training and len(dataset) % batch_size == 1:
        if len(dataset) == 1 or batch_size < 3:
            raise ValueError("无法构造至少有两个样本的训练批次。")
        return DataLoader(dataset, batch_sampler=TrainingBatches(len(dataset), batch_size, seed), **common)
    return DataLoader(dataset, batch_size=batch_size, shuffle=training, **common)


def main():
    parser = argparse.ArgumentParser(description="Species-specific adaptation with a frozen encoder")
    parser.add_argument("--method", choices=("clr", "net"), required=True)
    parser.add_argument("--species", required=True, choices=SPECIES)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/paper.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--epochs", type=int, help="Override the downstream training schedule")
    parser.add_argument("--fraction", type=float, default=1.0, choices=(0.25, 0.5, 0.75, 1.0))
    parser.add_argument("--ablation", choices=ABLATIONS, default="full", help="Tables 5 and 6")
    args = parser.parse_args()
    method = args.method
    if method == "net" and args.ablation != "full":
        parser.error("Tables 5 and 6 use MHMT-CLR. Specify --method clr for ablations.")
    paper = json.loads(args.config.read_text(encoding="utf-8"))
    seeds = args.seeds or paper["seeds"]
    if len(seeds) != len(set(seeds)):
        raise ValueError("运行种子不可重复。")
    config = {**paper["downstream"], **paper["species"][args.species]}
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if config["epochs"] < 1:
        raise ValueError("训练轮数必须为正数。")
    device = choose_device(args.device)
    variant = f"{args.ablation}_fraction{args.fraction:g}"
    output = args.output_dir / method / args.species / variant
    if any((output / f"seed_{seed}").exists() for seed in seeds):
        raise FileExistsError("输出中已有同种子运行；请使用新的 --output-dir。")
    source_hash = content_hash(args.checkpoint)
    results = []
    for seed in seeds:
        seed_everything(seed)
        datasets, classes = make_datasets(args.data_root, args.fraction, seed=seed, species=args.species)
        if len(classes) != SPECIES[args.species]:
            raise ValueError("数据类别数与物种分支不一致。")
        loaders = {
            split: build_loader(dataset, split == "train", config["batch_size"], seed, args.workers, device)
            for split, dataset in datasets.items()
        }
        model = MHMT(args.species, args.ablation)
        model.load_source(args.checkpoint, method)
        seed_everything(seed)
        metadata = {
            "method": method, "stage": "downstream", "species": args.species,
            "seed": seed, "classes": classes,
            "source_sha256": source_hash,
            "split_protocol": datasets["train"].protocol,
            "ablation": args.ablation,
            "fraction": args.fraction,
        }
        run_output = output / f"seed_{seed}"
        run_output.mkdir(parents=True)

        split_record = {
            split: [path.relative_to(args.data_root).as_posix() for path, _ in dataset.samples]
            for split, dataset in datasets.items()
        }
        save_json(run_output / "split.json", split_record)
        results.append(train_branch(model, loaders, device, config, run_output, metadata))
    save_json(output / "runs.json", results)
    if len(results) > 1:
        save_json(output / "summary.json", summarize(results))
    print(f"结果保存至 {output}，所有指标使用 0–1 比例。", flush=True)


if __name__ == "__main__":
    main()
