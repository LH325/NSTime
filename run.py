"""Run an NSTime forecast or a component ablation."""
import argparse
from pathlib import Path
import random

import numpy as np
import torch

from data_provider.data_factory import data_dict
from exp.exp_main import Exp_Main
from models.NSTimeAblation import VARIANTS


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["NSTime"], default="NSTime")
    parser.add_argument("--model_id", default="ETTh1")
    parser.add_argument("--is_training", type=int, choices=[0, 1], default=1,
                        help="Train and test (1) or load a checkpoint and test (0)")
    parser.add_argument("--random_seed", type=int, default=2024)
    parser.add_argument("--checkpoints", default="./checkpoints/")

    data = parser.add_argument_group("Data")
    data.add_argument("--root_path", default="../Timeseriesdata")
    data.add_argument("--data_path", default="ETTh1.csv")
    data.add_argument("--data", choices=list(data_dict), default="ETTh1")
    data.add_argument("--features", choices=["M"], default="M")
    data.add_argument("--target", default="OT")
    data.add_argument("--freq", default="h")
    data.add_argument("--seq_len", type=int, default=96)
    data.add_argument("--label_len", type=int, default=0)
    data.add_argument("--pred_len", type=int, default=96)
    data.add_argument("--enc_in", type=int, default=7)
    data.add_argument("--dec_in", type=int, default=7)
    data.add_argument("--c_out", type=int, default=7)

    model = parser.add_argument_group("NSTime")
    model.add_argument("--cycle", type=int, default=24)
    model.add_argument("--use_revin", type=int, choices=[0, 1], default=1)
    model.add_argument("--model_type", choices=["mlp", "linear"], default="mlp")
    model.add_argument("--head", default="deep",
                       choices=["shallow", "deep", "mixer", "mixer_plain", "shallow_plain"])
    activations = ["relu", "gelu", "silu", "tanh"]
    model.add_argument("--detail_act", choices=activations, default="tanh")
    model.add_argument("--main_act1", choices=activations, default="silu")
    model.add_argument("--main_act2", choices=activations, default="relu")
    model.add_argument("--d_model", type=int, default=64)
    model.add_argument("--hidden", type=int, default=336)
    model.add_argument("--detail_dropout", type=float, default=0.1)
    model.add_argument("--main_dropout", type=float, default=0.4)
    model.add_argument("--cycle_rank", type=int, default=64)
    model.add_argument("--cycle_kernel", type=int, default=5)
    model.add_argument("--high_rank", type=int, default=64)
    model.add_argument("--high_kernel", type=int, default=1)

    ablation = parser.add_argument_group("Tables 2 and 10")
    ablation.add_argument("--ablation", choices=VARIANTS, help="Train or evaluate one ablation")
    ablation.add_argument("--ablation_gate_init", type=float, default=argparse.SUPPRESS,
                          help="Initial logit of the NSF gates for the selected configuration")

    train = parser.add_argument_group("Training")
    train.add_argument("--batch_size", type=int, default=128)
    train.add_argument("--learning_rate", type=float, default=0.005)
    train.add_argument("--train_epochs", type=int, default=15)
    train.add_argument("--patience", type=int, default=3)
    train.add_argument("--loss", choices=["mse"], default="mse")
    train.add_argument("--lradj", choices=["type1"], default="type1")
    train.add_argument("--pct_start", type=float, default=0.3)
    train.add_argument("--itr", type=int, default=1)
    train.add_argument("--num_workers", type=int, default=0)
    train.add_argument("--single_gpu", action="store_true", help="Single-device mode (default)")
    train.add_argument("--gpu", type=int, default=0)

    args = parser.parse_args(argv)
    # Allow the repository to be nested one level below the data's sibling.
    root = Path(args.root_path)
    if root == Path("../Timeseriesdata") and not root.exists():
        parent_data = Path("..") / root
        if (parent_data / args.data_path).is_file():
            args.root_path = str(parent_data)
    if not (Path(args.root_path) / args.data_path).is_file():
        parser.error(f"Cannot find {args.data_path} under {args.root_path}. Set --root_path.")
    return args


def main():
    args = parse_args()
    if args.ablation:
        from exp.exp_ablation import run_ablation
        return run_ablation(args)

    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)
    setting = (f"{args.model_id}_{args.model}_{args.data}_ft{args.features}"
               f"_sl{args.seq_len}_pl{args.pred_len}_cycle{args.cycle}"
               f"_{args.model_type}_seed{args.random_seed}")
    print(f"{setting} | data {Path(args.root_path) / args.data_path}")
    for _ in range(args.itr if args.is_training else 1):
        experiment = Exp_Main(args)
        if args.is_training:
            experiment.train(setting)
        experiment.test(setting)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
