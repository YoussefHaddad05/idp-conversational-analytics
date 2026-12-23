"""Sequence labeling models and shared base interface."""

from idp_analytics.models.base import BaseSequenceTagger, count_parameters

__all__ = ["BaseSequenceTagger", "count_parameters"]
