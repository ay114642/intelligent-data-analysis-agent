"""
Pydantic模型 —— API请求/响应定义
"""

from pydantic import BaseModel, Field
from typing import Optional


class AnalyseRequest(BaseModel):
    session_id: str = Field(..., description="会话ID")
    query: str = Field(..., description="用户自然语言问题")


class AnalyseResponse(BaseModel):
    session_id: str
    intent: str
    matched_methods: list[str] = []
    execution_stdout: str = ""
    execution_stderr: str = ""
    has_images: bool = False
    interpretation: str = ""
    report_url: str = ""
    error: str = ""


class SessionInfo(BaseModel):
    session_id: str
    filename: str
    shape: str
    columns: list[str]
    dtypes: dict
