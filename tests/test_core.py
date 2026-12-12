import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from duplexflow.model import DuplexFlow
from duplexflow.projection import project_backbone_suite_atom37
from rna_backbone_design.analysis.full_atom_utils import get_ring_local_positions, write_full_atom_pdb
from rna_backbone_design.models.nucleobase_flow_model_rel_v2 import _compose_bb_rel, _decompose_to_rel


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return OmegaConf.load(ROOT / "configs/duplexflow.yaml")


def test_default_configuration(config):
    assert config.model.knn_edges.k_bb == 32
    assert config.model.knn_edges.k_base == 32
    assert config.model.predicted_feedback.enabled
    assert config.experiment.training.seq_loss_weight == 0
    assert config.experiment.checkpointer.every_n_epochs == 20
    assert config.experiment.checkpointer.save_top_k == -1
    assert config.inference.interpolant.sampling.num_timesteps == 100
    assert config.inference.evalsuite.constants.rmsd_thresh == 5.5


def test_frame_round_trip():
    rotation = torch.eye(3).expand(1, 8, 3, 3).clone()
    translation = torch.randn(1, 8, 3)
    relative = torch.randn(1, 8, 3)
    absolute_rotation, absolute_translation = _compose_bb_rel(rotation, translation, rotation, relative)
    recovered_rotation, recovered_translation = _decompose_to_rel(rotation, translation, absolute_rotation, absolute_translation)
    torch.testing.assert_close(recovered_rotation, rotation)
    torch.testing.assert_close(recovered_translation, relative)


def test_projection_finite_and_preserves_anchors():
    torch.manual_seed(123)
    atoms = torch.randn(1, 8, 37, 3)
    projected = project_backbone_suite_atom37(atoms)
    assert projected.shape == atoms.shape
    assert torch.isfinite(projected).all()
    torch.testing.assert_close(projected[:, :, :5], atoms[:, :, :5])
    torch.testing.assert_close(projected[:, :, 6:9], atoms[:, :, 6:9])


def test_dual_stream_forward(config):
    torch.set_num_threads(2)
    torch.manual_seed(123)
    model_config = OmegaConf.create(OmegaConf.to_container(config.model, resolve=True))
    model_config.ipa.num_blocks = 1
    model = DuplexFlow(model_config).eval()
    n = 8
    rotation = torch.eye(3).expand(1, n, 3, 3).clone()
    features = {
        "res_mask": torch.ones(1, n),
        "t": torch.tensor([[0.5]]),
        "trans_t": torch.randn(1, n, 3),
        "rotmats_t": rotation,
        "rel_frame_rot_t": rotation.clone(),
        "rel_frame_trans_t": torch.randn(1, n, 3),
    }
    with torch.no_grad():
        output = model(features)
    for key in ("pred_trans", "pred_rotmats", "pred_base_rot", "pred_base_trans", "pred_torsions"):
        assert torch.isfinite(output[key]).all(), key
    assert output["pred_trans"].shape == (1, n, 3)
    assert output["pred_base_rot"].shape == (1, n, 3, 3)


def test_fullatom_export(tmp_path):
    sequence = "ACGU"
    backbone = np.zeros((4, 37, 3), dtype=np.float32)
    rotations = np.repeat(np.eye(3)[None], 4, axis=0)
    translations = np.arange(12).reshape(4, 3).astype(float)
    output = tmp_path / "rna.pdb"
    write_full_atom_pdb(str(output), backbone, rotations, translations, sequence)
    text = output.read_text()
    assert "ATOM" in text
    assert set(get_ring_local_positions()) == set(sequence)


def test_release_is_self_contained():
    importlib.import_module("duplexflow.training")
    importlib.import_module("rna_backbone_design.data.datamodule_codesign")
    for name in ("train", "sample", "evaluate", "process_rna_pdb_files", "scripts.reconstruct_fullatom", "scripts.evaluate_coverage", "scripts.clashscore"):
        importlib.import_module(name)
    for name, module in list(sys.modules.items()):
        if name.startswith("rna_backbone_design") and getattr(module, "__file__", None):
            assert Path(module.__file__).resolve().is_relative_to(ROOT), name
