"""
CodesignDataset: extends PDBNABaseDataset to also expose RNA sequence (seq_1)
as compact 4-class indices {0=A, 1=C, 2=G, 3=U}.

Mapping from vocabulary.py global aatype to RNA-local index:
  'a'=20 → 0,  'c'=21 → 1,  'g'=22 → 2,  'u'=24 → 3,  others → 4 (unknown)
"""

import torch
from rna_backbone_design.data.pdb_na_dataset_base import PDBNABaseDataset

# vocabulary.py indices for RNA nucleotides (lowercase = RNA)
_AATYPE_TO_RNA = {20: 0, 21: 1, 22: 2, 24: 3}   # a→0, c→1, g→2, u→3
RNA_MASK_IDX   = 4   # used for padding / masked tokens during co-design

# Build a lookup tensor of size 35 (vocab size) → RNA local index
_RNA_LOOKUP = torch.full((35,), RNA_MASK_IDX, dtype=torch.long)
for _v, _r in _AATYPE_TO_RNA.items():
    _RNA_LOOKUP[_v] = _r


def aatype_to_rna_seq(aatype: torch.Tensor) -> torch.Tensor:
    """Map global aatype [N] (long) → RNA compact index [N] {0,1,2,3,4}."""
    aatype = aatype.long().clamp(0, len(_RNA_LOOKUP) - 1)
    return _RNA_LOOKUP.to(aatype.device)[aatype]


class CodesignDataset(PDBNABaseDataset):
    """
    Adds `seq_1` (RNA sequence as 4-class indices) to every sample.
    Everything else is identical to PDBNABaseDataset.
    """

    def _process_csv_row(self, processed_file_path):
        final_feats = super()._process_csv_row(processed_file_path)

        import numpy as np
        import rna_backbone_design.data.utils as du

        processed_feats = du.read_pkl(processed_file_path)
        processed_feats = du.parse_complex_feats(processed_feats)

        modeled_idx = processed_feats["modeled_idx"]
        min_idx = int(np.min(modeled_idx))
        max_idx = int(np.max(modeled_idx))

        # Trim aatype and is_na_mask to the modeled region (same slice as parent)
        aatype_full = np.array(processed_feats["aatype"])                    # [L]
        is_na_full  = np.array(processed_feats["is_na_residue_mask"]).astype(bool)  # [L]

        aatype_trimmed = aatype_full[min_idx: max_idx + 1]   # [L']
        is_na_trimmed  = is_na_full[min_idx: max_idx + 1]    # [L']

        aatype_na = aatype_trimmed[is_na_trimmed]             # [N_na]
        final_feats["seq_1"] = aatype_to_rna_seq(torch.tensor(aatype_na).long())
        return final_feats
