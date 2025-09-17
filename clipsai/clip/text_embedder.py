"""Embed text using the Roberta model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from clipsai.utils.dependencies import (
    require_sentence_transformers,
    require_torch,
)

if TYPE_CHECKING:  # pragma: no cover - type checking only
    from torch import Tensor


class TextEmbedder:
    """
    A class for embedding text using the Roberta model.
    """

    def __init__(self) -> None:
        """
        Parameters
        ----------
        None
        """
        sentence_transformers = require_sentence_transformers()
        SentenceTransformer = sentence_transformers.SentenceTransformer
        self.__model = SentenceTransformer("all-roberta-large-v1")

    def embed_sentences(self, sentences: Sequence[str]) -> "Tensor":
        """
        Creates embeddings for each sentence in sentences

        Parameters
        ----------
        sentences: list
            a list of N sentences

        Returns
        -------
        - sentence_embeddings: torch.tensor
            a tensor of N x E where n is a sentence and e
            is an embedding for that sentence
        """
        torch = require_torch()
        return torch.tensor(self.__model.encode(sentences))
