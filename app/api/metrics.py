from fastapi import APIRouter, Depends, HTTPException, status

from app.auth.database import User
from app.auth.dependencies import get_current_user
from app.observability.database import get_metrics_snapshot


router = APIRouter()


@router.get("/metrics")
def get_metrics(current_user: User = Depends(get_current_user)) -> dict[str, object]:
    if current_user.role != "hr":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only HR users can view metrics.",
        )
    return get_metrics_snapshot()
