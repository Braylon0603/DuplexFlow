"""Train DuplexFlow with periodic checkpoints and optional multi-GPU DDP."""

import os
from pathlib import Path
import hydra
import torch
from omegaconf import DictConfig
from omegaconf import OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.strategies import DDPStrategy
from duplexflow.training import DuplexFlowModule
from duplexflow.data.datamodule import RNAStructureDataModule
from duplexflow.callbacks import NanGradientCallback


@hydra.main(version_base=None, config_path="configs", config_name="duplexflow")
def main(cfg: DictConfig) -> None:
    seed_everything(int(cfg.experiment.seed), workers=True)
    torch.multiprocessing.set_sharing_strategy("file_system")
    torch.set_float32_matmul_precision("high")
    if not Path(cfg.data_cfg.csv_path).is_file():
        raise FileNotFoundError(
            "Prepare RNA metadata and set data_cfg.csv_path before training."
        )
    model = DuplexFlowModule(cfg)
    data = RNAStructureDataModule(data_cfg=cfg.data_cfg)
    checkpoint = ModelCheckpoint(
        **OmegaConf.to_container(cfg.experiment.checkpointer, resolve=True)
    )
    if cfg.experiment.log_wandb:
        logger = WandbLogger(
            **OmegaConf.to_container(cfg.experiment.wandb, resolve=True)
        )
    else:
        logger = CSVLogger("logs", name="duplexflow")
    trainer_options = OmegaConf.to_container(cfg.experiment.trainer, resolve=True)
    backend = trainer_options.pop("ddp_backend", "nccl")
    devices = int(cfg.experiment.num_devices)
    strategy = (
        DDPStrategy(process_group_backend=backend, find_unused_parameters=True)
        if devices > 1
        else "auto"
    )
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        config_path = Path(cfg.experiment.checkpointer.dirpath) / "config.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, config_path)
    trainer = Trainer(
        **trainer_options,
        devices=devices,
        strategy=strategy,
        callbacks=[checkpoint, NanGradientCallback()],
        logger=logger,
        use_distributed_sampler=False,
    )
    trainer.fit(
        model, datamodule=data, ckpt_path=cfg.experiment.warm_start, weights_only=False
    )


if __name__ == "__main__":
    main()
