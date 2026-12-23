from collections.abc import Mapping, Sequence

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.llm.client import (
    LLMAPIError,
    LLMClient,
    LLMConfigurationError,
    LLMTimeoutError,
)
from app.llm.prompts import HR_SYSTEM_PROMPT

router = APIRouter()


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    answer: str


def get_llm_client() -> LLMClient:
    return LLMClient()


@router.post("/chat", response_model=ChatResponse)
def post_chat(
    request: ChatRequest,
    llm_client: LLMClient = Depends(get_llm_client),
) -> ChatResponse:
    messages: Sequence[Mapping[str, str]] = (
        {"role": "system", "content": HR_SYSTEM_PROMPT},
        {"role": "user", "content": request.message},
    )
    try:
        answer = llm_client.generate(messages)
    except LLMConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except LLMTimeoutError as error:
        raise HTTPException(status_code=504, detail=str(error)) from error
    except LLMAPIError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    return ChatResponse(answer=answer)
