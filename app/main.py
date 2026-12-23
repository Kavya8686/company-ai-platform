from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.api.health import router as health_router

app = FastAPI(title="Company AI Assistant")
app.include_router(health_router, tags=["health"])
app.include_router(chat_router, tags=["chat"])
