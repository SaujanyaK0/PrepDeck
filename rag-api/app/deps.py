import logging
import re
from functools import lru_cache

from fastapi import Header, HTTPException, status

from app.config import settings

logger = logging.getLogger(__name__)

_USER_ID_PATTERN = re.compile(r"[A-Za-z0-9._@:-]{1,128}")


@lru_cache(maxsize=1)
def _warn_dev_auth() -> None:
    logger.warning(
        "DEV MODE AUTH: the X-User-Id header is trusted without verification. "
        "Anyone who can reach this API can act as any user."
    )


def get_current_user_id(
    x_user_id: str | None = Header(default=None, alias="X-User-Id"),
) -> str:
    """Return the caller's user ID. Development only: this is not authentication."""
    if settings.app_env.strip().lower() != "development":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is not configured for this environment.",
        )

    user_id = (x_user_id or "").strip()
    if not _USER_ID_PATTERN.fullmatch(user_id):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="A valid X-User-Id header is required.",
        )

    _warn_dev_auth()
    return user_id