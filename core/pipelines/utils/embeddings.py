from typing import Union

import numpy as np

from core.configuration.entities import Embeddings
from providers.layerAI.ada import ADA
from providers.layerAI.embedding_model_on_prem import EmbeddingModelOnPrem


def get_embedding_model(model_name: Embeddings = "ONPREM") -> Union[ADA, EmbeddingModelOnPrem]:
    if model_name == "ADA":
        model = ADA()
    elif model_name == "ONPREM":
        model = EmbeddingModelOnPrem()
    else:
        raise ValueError(f"model '{model_name}' not implemented")

    return model


def generate_embeddings_list_sentences(texts: list, embeddings_engine: Union[ADA, EmbeddingModelOnPrem]):
    """
    Convert text to embeddings.
    :param texts: List of reasoning texts for the same identifier (e.g., same competence).
    :param embeddings_engine: engine to be used to compute the embedding of the sentences
    """
    return [np.array(embeddings_engine.get_embedding(t)) for t in texts]
