from typing import List
from langchain.chains.combine_documents.stuff import StuffDocumentsChain
from langchain.docstore.document import Document

from langchain_google_genai import ChatGoogleGenerativeAI
from knowledge_gpt.core.debug import FakeChatModel
from langchain.chat_models.base import BaseChatModel


def pop_docs_upto_limit(
    query: str, chain: StuffDocumentsChain, docs: List[Document], max_len: int
) -> List[Document]:
    """Pops documents from a list until the final prompt length is less
    than the max length."""

    token_count: int = chain.prompt_length(docs, question=query)  # type: ignore

    while token_count > max_len and len(docs) > 0:
        docs.pop()
        token_count = chain.prompt_length(docs, question=query)  # type: ignore

    return docs


def get_llm(model: str, **kwargs) -> BaseChatModel:
    if model == "debug":
        return FakeChatModel()

    if "gemini" in model:
        # Extract google_api_key and rename to api_key for Google SDK
        google_api_key = kwargs.pop("google_api_key", None)
        if google_api_key:
            kwargs["api_key"] = google_api_key
        return ChatGoogleGenerativeAI(model=model, **kwargs)  # type: ignore

    raise NotImplementedError(f"Model {model} not supported!")
