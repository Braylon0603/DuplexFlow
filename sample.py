"""Sample RNA backbone coordinates and absolute nucleobase frames."""

import time
from pathlib import Path
import hydra
import torch
from omegaconf import DictConfig
from omegaconf import OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning import seed_everything
from duplexflow.training import DuplexFlowModule
from duplexflow.data.dataset import LengthDataset


def sample(cfg: DictConfig) -> None:
    checkpoint_path = Path(cfg.inference.ckpt_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "Provide a trusted DuplexFlow checkpoint via inference.ckpt_path."
        )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    inference = OmegaConf.create(OmegaConf.to_container(cfg.inference, resolve=True))
    OmegaConf.set_struct(cfg, False)
    OmegaConf.set_struct(checkpoint["hyper_parameters"]["cfg"], False)
    checkpoint_cfg = checkpoint["hyper_parameters"]["cfg"]
    OmegaConf.set_struct(checkpoint_cfg.model, False)
    if "message_passing" not in checkpoint_cfg.model and "nfmp" in checkpoint_cfg.model:
        checkpoint_cfg.model.message_passing = checkpoint_cfg.model.nfmp
    cfg = OmegaConf.merge(cfg, checkpoint["hyper_parameters"]["cfg"])
    OmegaConf.set_struct(cfg, False)
    cfg.inference = inference
    output = Path(inference.output_dir) / inference.name
    output.mkdir(parents=True, exist_ok=True)
    cfg.experiment.checkpointer.dirpath = str(output / ".runtime")
    seed_everything(int(inference.seed), workers=True)
    torch.set_float32_matmul_precision("high")
    model = DuplexFlowModule(cfg)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    model._infer_cfg = inference
    model._samples_cfg = inference.samples
    model._output_dir = str(output)
    OmegaConf.save(cfg, output / "config.yaml")
    loader = torch.utils.data.DataLoader(
        LengthDataset(inference.samples), batch_size=1, shuffle=False
    )
    devices = int(inference.num_gpus)
    trainer = Trainer(
        accelerator="gpu",
        devices=devices,
        strategy="ddp" if devices > 1 else "auto",
        logger=False,
        enable_checkpointing=False,
    )
    start = time.monotonic()
    trainer.predict(model, dataloaders=loader)
    print(f"Samples saved to {output}; elapsed {time.monotonic() - start:.2f}s")


@hydra.main(version_base=None, config_path="configs", config_name="duplexflow")
def main(cfg: DictConfig) -> None:
    if cfg.inference.run_inference:
        sample(cfg)
    if cfg.inference.evaluation.run_eval:
        from evaluate import run_self_consistency

        run_self_consistency(cfg)


if __name__ == "__main__":
    main()
