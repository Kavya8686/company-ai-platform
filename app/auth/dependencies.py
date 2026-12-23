from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import InvalidTokenError

from app.auth.database import AuthConfigurationError, User, get_user_by_id
from app.auth.security import decode_access_token


_bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> User:
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing, invalid, or expired authentication token.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if credentials is None or credentials.scheme.casefold() != "bearer":
        raise unauthorized

    try:
        claims = decode_access_token(credentials.credentials)
    except AuthConfigurationError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error
    except InvalidTokenError:
        raise unauthorized

    user_id = claims.get("sub")
    token_role = claims.get("role")
    if not isinstance(user_id, str) or not isinstance(token_role, str):
        raise unauthorized

    user = get_user_by_id(user_id)
    if user is None or user.role != token_role:
        raise unauthorized
    return user
