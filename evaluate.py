"""Evaluate generated RNA with external sequence-design and folding models."""

import json
from pathlib import Path
import hydra
from omegaconf import DictConfig
from pytorch_lightning import seed_everything


def run_self_consistency(cfg: DictConfig) -> None:
    from duplexflow.evaluation.consistency import RefoldingEvaluator

    seed_everything(int(cfg.inference.seed), workers=True)
    try:
        evaluator = RefoldingEvaluator(cfg.inference.evaluation)
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Install the external gRNAde/RhoFold+ adapters; see docs/EVALUATION.md."
        ) from error
    samples = Path(cfg.inference.output_dir) / cfg.inference.name
    summary = evaluator.run(samples, Path(cfg.inference.evaluation.output_dir))
    print(json.dumps(summary, indent=2))


@hydra.main(version_base=None, config_path="configs", config_name="duplexflow")
def main(cfg: DictConfig) -> None:
    run_self_consistency(cfg)


if __name__ == "__main__":
    main()
