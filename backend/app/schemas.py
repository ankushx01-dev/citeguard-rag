from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class Citation(BaseModel):
    filename: str
    page: int
    text: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    prompt_version: str
