from fastapi import FastAPI, HTTPException
from langchain_core.exceptions import OutputParserException
from openai import OpenAIError
from pydantic import BaseModel, Field, field_validator

from app.rag import IndexUnavailable, ModelConfigurationError, Source, answer_question

app = FastAPI(title="中文 Markdown 文档知识库问答")


class Question(BaseModel):
    q: str = Field(max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)

    @field_validator("q")
    @classmethod
    def nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("问题不能为空")
        return value.strip()


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


class RetrievalResponse(BaseModel):
    retrieved: list[Source]


latest_retrieved: list[Source] | None = None


@app.get("/retrieve", response_model=RetrievalResponse, summary="查看最近一次问答的检索候选")
def get_latest_retrieval():
    retrieved = latest_retrieved
    if retrieved is None:
        raise HTTPException(404, "请先调用 /ask 提问。")
    return RetrievalResponse(retrieved=retrieved)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse, response_model_exclude_none=True)
def ask(request: Question):
    global latest_retrieved
    try:
        result = answer_question(request.q, request.top_k)
        latest_retrieved = result.retrieved
        return AskResponse(answer=result.answer, sources=result.sources)
    except (IndexUnavailable, ModelConfigurationError) as exc:
        raise HTTPException(503, str(exc)) from exc
    except (OpenAIError, OutputParserException) as exc:
        raise HTTPException(502, "模型请求失败或返回格式异常。") from exc

