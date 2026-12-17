import argparse
import os
from pathlib import Path

from mhmt.splits import corn_color_dir

os.environ.setdefault("MPLBACKEND", "Agg")


def parse_original_args(filename, species, stage, seed, epochs):
    folder = Path(filename).resolve().parent
    method = "net" if folder.name == "code" else "clr"
    parser = argparse.ArgumentParser(description=f"原始 {method}/{species}/{stage} 下游脚本")
    parser.add_argument("--checkpoint", required=True, type=Path,
                        help="与原脚本网络和键名匹配的本地历史 checkpoint")
    parser.add_argument("--data-root", type=Path, default=folder / "multi_data" / species,
                        help="train/test 根目录或 PlantVillage 的 raw/color 目录")
    parser.add_argument("--output-dir", type=Path,
                        default=folder.parent / "outputs" / "original" / method / species / stage)
    parser.add_argument("--seed", type=int, default=seed)
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.set_defaults(species=species, stratified=not (method == "clr" and stage == "tail"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stratified", dest="stratified", action="store_true", help="目录式数据逐类分层")
    mode.add_argument("--no-stratified", dest="stratified", action="store_false", help="目录式数据整池洗牌")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2:
        parser.error("训练轮数须为正，batch size 至少为 2。")
    args.checkpoint = args.checkpoint.resolve()
    args.data_root = args.data_root.resolve()
    args.output_dir = args.output_dir.resolve()
    if not args.checkpoint.is_file():
        parser.error(f"模型文件不存在：{args.checkpoint}")
    raw_corn = species == "corn" and corn_color_dir(args.data_root) is not None
    if not raw_corn and not all((args.data_root / part).is_dir() for part in ("train", "test")):
        parser.error("请提供 train/test 目录或玉米的 PlantVillage raw/color 目录。")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return args
