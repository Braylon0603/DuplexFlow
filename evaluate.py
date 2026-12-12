"""Optional gRNAde/RhoFold+ self-consistency, diversity and novelty evaluation."""

from pathlib import Path

import hydra
from omegaconf import DictConfig
from pytorch_lightning import seed_everything


def run_self_consistency(cfg: DictConfig) -> None:
    try:
        from rna_backbone_design.analysis.evalsuite import EvalSuite
    except ModuleNotFoundError as error:
        raise RuntimeError("Install the optional RNA-FrameFlow evaluation adapters and weights; see docs/EVALUATION.md.") from error
    options = cfg.inference.evalsuite
    output = Path(options.eval_save_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose an empty evaluation directory: existing EvalSuite list files must not be appended twice.")
    seed_everything(int(cfg.inference.seed), workers=True)
    suite = EvalSuite(save_dir=str(output), paths=options.paths, constants=options.constants, gpu_id1=options.gpu_id1, gpu_id2=options.gpu_id2)
    samples = str(Path(cfg.inference.output_dir) / cfg.inference.name)
    metrics = suite.perform_eval(samples, flatten_dir=True)
    suite.print_metrics(metrics)
    print("EvalSuite reports novelty as pdbTM (lower is better); manuscript novelty is 1 - pdbTM.")


@hydra.main(version_base=None, config_path="configs", config_name="duplexflow")
def main(cfg: DictConfig) -> None:
    run_self_consistency(cfg)


if __name__ == "__main__":
    main()
