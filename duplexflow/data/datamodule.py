# -------------------------------------------------------------------------------------------------------------------------------------
# Following code curated for MMDiff (https://github.com/Profluent-Internships/MMDiff):
# -------------------------------------------------------------------------------------------------------------------------------------

import torch, math
from beartype.typing import Any
from beartype.typing import Dict
from beartype.typing import Optional
from pytorch_lightning import LightningDataModule
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data.distributed import dist
from torch.utils.data import DataLoader
from duplexflow.data.dataset import RNAStructureDataset


class RNAStructureDataModule(LightningDataModule):
    def __init__(self, data_cfg, inference_cfg=None):
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.data_cfg = data_cfg
        self.data_train = None
        self.data_val = None
        self.sampler_train = None
        self.sampler_val = None

    def prepare_data(self):
        """Download data if needed.
        Do not use it to assign state (self.x = y).
        """
        pass

    def setup(self, stage):
        self.data_train = RNAStructureDataset(self.hparams.data_cfg, is_training=True)
        self.data_val = RNAStructureDataset(self.hparams.data_cfg, is_training=False)

    def train_dataloader(self, rank=None, num_replicas=None):
        num_workers = self.data_cfg.num_workers
        lb = RNALengthBatcher(
            sampler_cfg=self.data_cfg,
            metadata_csv=self.data_train.csv,
            rank=rank,
            num_replicas=num_replicas,
        )
        return DataLoader(
            self.data_train,
            batch_sampler=lb,
            num_workers=num_workers,
            prefetch_factor=None if num_workers == 0 else self.data_cfg.prefetch_factor,
            pin_memory=False,
            persistent_workers=True if num_workers > 0 else False,
        )

    def val_dataloader(self):
        if dist.is_available() and dist.is_initialized():
            val_samp = DistributedSampler(self.data_val, shuffle=False)
        else:
            val_samp = None
        return DataLoader(
            self.data_val,
            sampler=val_samp,
            num_workers=2,
            prefetch_factor=2 if 2 > 0 else None,
            persistent_workers=True if 2 > 0 else False,
        )

    def teardown(self, stage: Optional[str] = None):
        """Clean up after fit or test."""
        pass

    def state_dict(self):
        """Extra things to save to checkpoint."""
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """Things to do when loading checkpoint."""
        pass


"\nTaken from\nhttps://github.com/microsoft/protein-frame-flow/blob/main/data/pdb_dataloader.py#L162\n"


class RNALengthBatcher:
    def __init__(
        self,
        sampler_cfg,
        metadata_csv,
        seed=123,
        shuffle=True,
        num_replicas=None,
        rank=None,
    ):
        super().__init__()
        if num_replicas is None:
            self.num_replicas = (
                dist.get_world_size()
                if dist.is_available() and dist.is_initialized()
                else 1
            )
        else:
            self.num_replicas = num_replicas
        if rank is None:
            self.rank = (
                dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
            )
        else:
            self.rank = rank
        self._sampler_cfg = sampler_cfg
        self._data_csv = metadata_csv
        self._num_batches = math.ceil(len(self._data_csv) / self.num_replicas)
        self._data_csv["index"] = list(range(len(self._data_csv)))
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0
        self.max_batch_size = self._sampler_cfg.max_batch_size

    def _replica_epoch_batches(self):
        rng = torch.Generator()
        rng.manual_seed(self.seed + self.epoch)
        if self.shuffle:
            indices = torch.randperm(len(self._data_csv), generator=rng).tolist()
        else:
            indices = list(range(len(self._data_csv)))
        if len(self._data_csv) > self.num_replicas:
            replica_csv = self._data_csv.iloc[indices[self.rank :: self.num_replicas]]
        else:
            replica_csv = self._data_csv
        sample_order = []
        for seq_len, len_df in replica_csv.groupby("modeled_na_seq_len"):
            if self._sampler_cfg.linear_effect:
                max_batch_size = min(
                    self.max_batch_size,
                    self._sampler_cfg.max_num_res_squared // seq_len + 1,
                )
            else:
                max_batch_size = min(
                    self.max_batch_size,
                    self._sampler_cfg.max_num_res_squared // seq_len**2 + 1,
                )
            num_batches = math.ceil(len(len_df) / max_batch_size)
            for i in range(num_batches):
                batch_df = len_df.iloc[i * max_batch_size : (i + 1) * max_batch_size]
                batch_indices = batch_df["index"].tolist()
                sample_order.append(batch_indices)
        new_order = torch.randperm(len(sample_order), generator=rng).numpy().tolist()
        return [sample_order[i] for i in new_order]

    def _create_batches(self):
        all_batches = []
        num_augments = -1
        while len(all_batches) < self._num_batches:
            all_batches.extend(self._replica_epoch_batches())
            num_augments += 1
            if num_augments > 1000:
                raise ValueError("Exceeded number of augmentations.")
        if len(all_batches) >= self._num_batches:
            all_batches = all_batches[: self._num_batches]
        self.sample_order = all_batches

    def __iter__(self):
        self._create_batches()
        self.epoch += 1
        return iter(self.sample_order)

    def __len__(self):
        if hasattr(self, "sample_order"):
            return len(self.sample_order)
        else:
            return self._num_batches
