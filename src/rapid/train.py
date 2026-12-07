"""Train RAPID on AV2 data with baked multi-agent Frenet route tensors."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from .assets import bind_frenet_assets
from .backend import datamodule_class, model_class


def _batches(value: str) -> int | float:
    try:
        count = int(value)
    except ValueError:
        fraction = float(value)
        if not 0 < fraction <= 1:
            raise argparse.ArgumentTypeError("a batch fraction must lie in (0, 1]")
        return fraction
    if count < 1:
        raise argparse.ArgumentTypeError("a batch count must be positive")
    return count


def _parser(backend_root: str | None, *, load_runtime: bool = True) -> tuple[argparse.ArgumentParser, type | None]:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Install the training dependencies to see architecture and route-prior options.",
    )
    model = model_class(backend_root) if load_runtime else None
    if model is not None:
        model.add_model_specific_args(parser)
    parser.add_argument("--backend-root", default=os.environ.get("RAPID_BACKEND_ROOT"), help="Optional legacy Frenet checkout")
    parser.add_argument("--dataset-root", "--root", dest="root", required=True, type=Path)
    parser.add_argument("--pca-dir", required=True, type=Path)
    parser.add_argument("--qcnet-checkpoint", dest="qcnet_ckpt_path", type=Path)
    for split in ("train", "val"):
        parser.add_argument(f"--{split}-processed-dir", type=Path)
        parser.add_argument(f"--{split}-raw-dir", type=Path)
        parser.add_argument(f"--{split}-route-samples-pkl", type=Path)
    parser.add_argument("--train-batch-size", type=int, default=96)
    parser.add_argument("--val-batch-size", type=int, default=96)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--accelerator", default="auto")
    parser.add_argument("--devices", default="1")
    parser.add_argument("--max-epochs", type=int, default=64)
    parser.add_argument("--validate-every", type=int, default=1)
    parser.add_argument("--disable-validation", action="store_true")
    parser.add_argument("--num-sanity-val-steps", type=int, default=1)
    parser.add_argument("--limit-train-batches", type=_batches)
    parser.add_argument("--limit-val-batches", type=_batches)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/rapid"))
    parser.add_argument("--checkpoint-monitor", default="val_minJFDE_frenet")
    parser.add_argument("--keep-checkpoints", type=int, default=3)
    parser.add_argument("--resume", type=Path, help="Trusted Lightning checkpoint to resume")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--std_reg", type=float, default=0.3)
    parser.add_argument("--cond_norm", type=int, choices=[0, 1], default=0)

    parser.set_defaults(
        use_frenet_target=True,
        use_route_condition=True,
        prior_type="route",
        route_prior_multi_speed=True,
        route_prior_multi_prototype=True,
        route_prior_std=0.5,
        route_prior_max_speed_straight=20.0,
        route_prior_max_speed_turn=8.0,
        route_prior_max_speed_uturn=5.0,
        route_prior_profile_std=0.7,
        route_prior_profile_mode="repeat",
        qcnet_ckpt_path=None,
        path_pca_s_mean=None,
        path_pca_VT_k=None,
        path_pca_latent_mean=None,
        path_pca_latent_std=None,
        cluster="traj",
        cluster_max_thre=2.5,
        cluster_mean_thre=2.5,
        guid_sampling="no_guid",
        guid_task="none",
        guid_method="none",
        guid_plot="no_plot",
        cost_param_costl=1.0,
        cost_param_threl=1.0,
        filter_long_future_progress=True,
        max_future_progress_m=170.0,
        test_batch_size=96,
    )
    return parser, model


def _data_paths(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"dataset root is not a directory: {root}")
    args.root = str(root)
    splits = ("train",) if args.disable_validation else ("train", "val")
    for split in splits:
        processed_name = f"{split}_processed_dir"
        raw_name = f"{split}_raw_dir"
        samples_name = f"{split}_route_samples_pkl"
        processed = Path(getattr(args, processed_name) or root / split / "processed").expanduser().resolve()
        raw = Path(getattr(args, raw_name) or root / split).expanduser().resolve()
        samples = getattr(args, samples_name)
        baked = processed.is_dir() and any(
            file.is_file() and file.suffix in (".pkl", ".pickle") for file in processed.iterdir()
        )
        if not baked and not (raw.is_dir() and samples and samples.expanduser().is_file()):
            parser.error(f"{split} needs baked graph pickles or a raw split with --{split}-route-samples-pkl")
        setattr(args, processed_name, str(processed))
        setattr(args, raw_name, str(raw))
        setattr(args, samples_name, str(samples.expanduser().resolve()) if samples else None)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--backend-root", default=os.environ.get("RAPID_BACKEND_ROOT"), help="Optional legacy Frenet checkout")
    location, _ = bootstrap.parse_known_args(argv)
    try:
        parser, model_type = _parser(location.backend_root)
    except ImportError as error:
        if {"-h", "--help"}.intersection(argv) and location.backend_root is None:
            parser, model_type = _parser(None, load_runtime=False)
        else:
            bootstrap.error(f"{error}. Check the training dependencies in the README.")
    except (ValueError, AttributeError) as error:
        bootstrap.error(str(error))
    args = parser.parse_args(argv)
    if model_type is None:
        parser.error("install RAPID with the training dependencies")
    if args.prior_type != "route" or args.diff_type != "opd" or not args.route_prior_multi_prototype:
        parser.error("RAPID training requires the route prototype prior and OPD")
    if not args.qcnet_ckpt_path:
        parser.error("--qcnet-checkpoint is required")
    args.qcnet_ckpt_path = str(Path(args.qcnet_ckpt_path).expanduser().resolve())
    if not Path(args.qcnet_ckpt_path).is_file():
        parser.error(f"QCNet checkpoint not found: {args.qcnet_ckpt_path}")
    if args.resume is not None and not args.resume.expanduser().is_file():
        parser.error(f"resume checkpoint not found: {args.resume}")
    _data_paths(args, parser)
    try:
        bind_frenet_assets(args, args.pca_dir)
    except FileNotFoundError as error:
        parser.error(str(error))

    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
    from pytorch_lightning.loggers import TensorBoardLogger

    pl.seed_everything(args.seed, workers=True)
    module_type = datamodule_class(location.backend_root)
    model = model_type(args)
    model.add_extra_param(args)
    datamodule = module_type(**vars(args))

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    logger = TensorBoardLogger(save_dir=str(output), name="lightning_logs")
    checkpoint = ModelCheckpoint(
        monitor="train_loss_epoch" if args.disable_validation else args.checkpoint_monitor,
        save_top_k=args.keep_checkpoints,
        save_last=True,
        mode="min",
    )
    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=args.devices,
        logger=logger,
        default_root_dir=output,
        callbacks=[checkpoint, LearningRateMonitor(logging_interval="epoch")],
        max_epochs=args.max_epochs,
        check_val_every_n_epoch=args.validate_every,
        num_sanity_val_steps=0 if args.disable_validation else args.num_sanity_val_steps,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=0 if args.disable_validation else args.limit_val_batches,
    )
    if trainer.is_global_zero:
        config = Path(logger.log_dir) / "training_args.json"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(json.dumps(vars(args), default=str, indent=2) + "\n", encoding="utf-8")
    resume = str(args.resume.expanduser().resolve()) if args.resume else None
    if args.disable_validation:
        datamodule.train_dataset = datamodule._build_dataset("train")
        trainer.fit(model, train_dataloaders=datamodule.train_dataloader(), ckpt_path=resume)
    else:
        trainer.fit(model, datamodule=datamodule, ckpt_path=resume)


if __name__ == "__main__":
    main()
