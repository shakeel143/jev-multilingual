"""Urdu and Sindhi decision models. Importing the package does not download a model."""

from .api import (
    DEFAULT_MODEL, JevUrdu, choice, yes_no,
    PRESETS, SINDHI_PRESETS,
    SINDHI_TOPICS, SINDHI_SENTIMENTS, SINDHI_PRIORITIES, SINDHI_ISSUES, SINDHI_RELATIONS,
)

__version__ = "0.1.0"
__all__ = [
    "DEFAULT_MODEL", "JevUrdu", "choice", "yes_no", "load",
    "PRESETS", "SINDHI_PRESETS",
    "SINDHI_TOPICS", "SINDHI_SENTIMENTS", "SINDHI_PRIORITIES", "SINDHI_ISSUES", "SINDHI_RELATIONS",
]

def load(model=DEFAULT_MODEL, *, device=None, token=None, revision=None,
         local_files_only=False):
    """Load a model from Hugging Face or a local checkpoint directory."""
    return JevUrdu(model, device=device, token=token, revision=revision,
                   local_files_only=local_files_only)
