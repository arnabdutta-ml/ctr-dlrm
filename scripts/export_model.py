"""Export a trained DLRM model for serving (TorchScript or state dict)."""

import argparse

import torch
import yaml

from src.models.dlrm import DLRM


def export_model(
    checkpoint_path: str,
    config_path: str,
    output_path: str,
    use_torchscript: bool = False,
) -> None:
    with open(config_path) as f:
        config = yaml.safe_load(f)

    model = DLRM(
        dense_dim=config["features"]["dense_dim"],
        embedding_table_sizes=config["features"]["hash_bucket_sizes"],
        embedding_dim=config["model"]["embedding_dim"],
        bottom_mlp_sizes=config["model"]["bottom_mlp_sizes"],
        top_mlp_sizes=config["model"]["top_mlp_sizes"],
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    if use_torchscript:
        dense_sample = torch.randn(1, config["features"]["dense_dim"])
        sparse_sample = torch.randint(0, 100, (1, config["features"]["sparse_features"]))
        traced = torch.jit.trace(model, (dense_sample, sparse_sample))
        traced.save(output_path)
        print(f"Exported TorchScript model to {output_path}")
    else:
        torch.save(model.state_dict(), output_path)
        print(f"Exported state dict to {output_path}")

    params = model.count_parameters()
    print(f"Model parameters: {params['total']:,}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export DLRM model")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint .pt")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", required=True, help="Output path")
    parser.add_argument("--torchscript", action="store_true",
                        help="Export as TorchScript (traced)")
    args = parser.parse_args()

    export_model(args.checkpoint, args.config, args.output, args.torchscript)


if __name__ == "__main__":
    main()
