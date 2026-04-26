from pydantic import BaseModel
from typing import Optional
from datetime import datetime

# ── User Schemas ───────────────────────────────────────────────────────────────
class UserCreate(BaseModel):
    username: str
    email: str
    password: str

class UserLogin(BaseModel):
    username: str
    password: str

class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    created_at: datetime

    class Config:
        from_attributes = True

# ── Token Schemas ──────────────────────────────────────────────────────────────
class Token(BaseModel):
    access_token: str
    token_type: str

# ── Todo Schemas ───────────────────────────────────────────────────────────────
class TodoCreate(BaseModel):
    title: str
    description: Optional[str] = None

class TodoUpdate(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    completed: Optional[bool] = None

class TodoResponse(BaseModel):
    id: int
    title: str
    description: Optional[str]
    completed: bool
    created_at: datetime
    user_id: int

    class Config:
        from_attributes = True