"""
CodesignDataModule: uses CodesignDataset instead of PDBNABaseDataset.
Everything else (batcher, sampler) is identical to PDBNABaseDataModule.
"""

from typing import Any, Dict, Optional
from rna_backbone_design.data.pdb_na_datamodule_base import PDBNABaseDataModule, RNALengthBatcher
from rna_backbone_design.data.dataset_codesign import CodesignDataset
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler, dist


class CodesignDataModule(PDBNABaseDataModule):

    def setup(self, stage):
        self.data_train = CodesignDataset(self.hparams.data_cfg, is_training=True)
        self.data_val   = CodesignDataset(self.hparams.data_cfg, is_training=False)

    def train_dataloader(self, rank=None, num_replicas=None):
        lb = RNALengthBatcher(
            sampler_cfg=self.data_cfg,
            metadata_csv=self.data_train.csv,
            rank=rank,
            num_replicas=num_replicas,
        )
        return DataLoader(
            self.data_train,
            batch_sampler=lb,
            num_workers=self.data_cfg.num_workers,
            prefetch_factor=None if self.data_cfg.num_workers == 0 else self.data_cfg.prefetch_factor,
            pin_memory=False,
            persistent_workers=True if self.data_cfg.num_workers > 0 else False,
        )

    def val_dataloader(self):
        val_samp = None
        if dist.is_available() and dist.is_initialized():
            val_samp = DistributedSampler(self.data_val, shuffle=False)
        return DataLoader(
            self.data_val,
            sampler=val_samp,
            num_workers=2,
            prefetch_factor=2,
            persistent_workers=True,
        )
