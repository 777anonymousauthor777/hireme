from typing import List, Optional

import pandas as pd


def concat_sentences(sentences: List[Optional[str]], separator: str) -> str:
    """
    Concatenating list of sentences by separator and removing empty ones
    """
    # removing empty sentences
    sentences = [s for s in sentences if s]

    return f"{separator}".join(sentences)


def create_resume(dtf: pd.DataFrame) -> pd.Series:
    """
    Concatenate columns to create the text of the resume that will be evaluated by LLMs.
    """
    return dtf.apply(lambda x: concat_sentences(sentences=[x["HIGHLIGHTS"], x["MOREINFO"]], separator="\n\n"), axis=1)
