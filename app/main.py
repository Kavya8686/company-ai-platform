from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.auth.database import initialize_database
from app.auth.routes import router as auth_router
from app.auth.security import get_jwt_secret, get_token_lifetime
from app.api.chat import router as chat_router
from app.api.health import router as health_router
from app.api.metrics import router as metrics_router
from app.mcp_server.database import initialize_tool_database
from app.observability.database import initialize_observability_database
from app.observability.middleware import RequestObservabilityMiddleware
from app.security.audit import initialize_security_database


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    get_jwt_secret()
    get_token_lifetime()
    initialize_database()
    initialize_tool_database()
    initialize_security_database()
    initialize_observability_database()
    yield


app = FastAPI(title="Company AI Assistant", lifespan=lifespan)
app.add_middleware(RequestObservabilityMiddleware)
app.include_router(auth_router, tags=["authentication"])
app.include_router(health_router, tags=["health"])
app.include_router(chat_router, tags=["chat"])
app.include_router(metrics_router, tags=["metrics"])
