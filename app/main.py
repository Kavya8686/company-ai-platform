from fastapi import FastAPI

from app.api.health import router as health_router

app = FastAPI(title="Company AI Assistant")
app.include_router(health_router, tags=["health"])
