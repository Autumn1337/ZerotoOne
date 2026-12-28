"""Train DPO or reference-free SimPO on OpenFrontier preference pairs."""

from functools import partial

import torch.distributed as dist

from zerotoone.posttrain.dpo import PreferenceConfig, PreferenceDataset, PreferenceTrainer
from zerotoone.posttrain.sft import run_training

if __package__:
    from .train_sft import common_parser, training_args
else:
    from train_sft import common_parser, training_args


def main():
    parser = common_parser(__doc__)
    parser.add_argument("--method", choices=("dpo", "simpo"), default="dpo")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--gamma-margin", type=float, default=0.0)
    parser.add_argument("--sft-loss-weight", type=float, default=0.0)
    parser.set_defaults(lr=5e-7)
    args = parser.parse_args()
    config = PreferenceConfig(
        method=args.method,
        beta=args.beta,
        gamma_margin=args.gamma_margin,
        sft_loss_weight=args.sft_loss_weight,
        chunk_size=args.ce_chunk_size,
    )
    inputs = training_args(args, config, PreferenceDataset)
    run_training(
        **inputs,
        make_trainer=partial(PreferenceTrainer, preference=inputs["train"].config),
        validate=PreferenceTrainer.validate,
        prepare=PreferenceTrainer.cache_reference,
    )


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
