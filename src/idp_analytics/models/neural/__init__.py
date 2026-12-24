"""Shared PyTorch neural sequence labeling components and models."""

from idp_analytics.models.neural.augmentation import SpanShuffleDataset, permute_bio_chunks
from idp_analytics.models.neural.bigru_crf import BiGRUCRF
from idp_analytics.models.neural.bilstm_crf import BiLSTMCRF
from idp_analytics.models.neural.crf import LinearChainCRF, build_iob2_constraint_masks
from idp_analytics.models.neural.embeddings import (
    LEXICAL_FEATURE_DIM,
    LockedDropout,
    WordCharEmbedding,
    extract_lexical_features,
)
from idp_analytics.models.neural.trainer import (
    ModelEMA,
    NeuralSequenceTrainer,
    build_rare_entity_sample_weights,
    compute_balanced_class_weights,
    resolve_device,
    set_seed,
)

__all__ = [
    "LEXICAL_FEATURE_DIM",
    "BiGRUCRF",
    "BiLSTMCRF",
    "LinearChainCRF",
    "LockedDropout",
    "ModelEMA",
    "NeuralSequenceTrainer",
    "SpanShuffleDataset",
    "WordCharEmbedding",
    "build_iob2_constraint_masks",
    "build_rare_entity_sample_weights",
    "compute_balanced_class_weights",
    "extract_lexical_features",
    "permute_bio_chunks",
    "resolve_device",
    "set_seed",
]
