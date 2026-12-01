"""Firebase Authentication + Demo RBAC verification and authorization dependencies."""

import base64
import hashlib
import hmac
import json
import time
from typing import Callable, Iterable, Optional

from fastapi import Depends, Header, HTTPException, status

from app.config import Settings, get_settings
from app.models.schemas import UserRole, UserSession

_firebase_app = None


def _get_firebase_auth(settings: Settings):
    global _firebase_app
    if not settings.firebase_credentials_path:
        return None
    try:
        import firebase_admin
        from firebase_admin import auth as fb_auth, credentials

        if _firebase_app is None:
            cred = credentials.Certificate(settings.firebase_credentials_path)
            _firebase_app = firebase_admin.initialize_app(cred)
        return fb_auth
    except Exception:
        return None


def create_demo_token(user: UserSession, settings: Settings, ttl_seconds: int = 86400) -> str:
    """Create a signed HMAC token for Demo RBAC mode (only when Firebase Auth is not configured)."""
    payload = {
        "uid": user.uid,
        "email": user.email,
        "display_name": user.display_name,
        "role": user.role.value,
        "auth_mode": "demo",
        "exp": int(time.time()) + ttl_seconds,
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(
        settings.jwt_demo_secret.encode("utf-8"),
        b64.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    return f"demo.{b64}.{sig}"


def verify_demo_token(token: str, settings: Settings) -> Optional[UserSession]:
    if not settings.demo_auth_enabled or not token.startswith("demo."):
        return None
    parts = token.split(".")
    if len(parts) != 3:
        return None
    _, b64, sig = parts
    expected_sig = hmac.new(
        settings.jwt_demo_secret.encode("utf-8"),
        b64.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return None
    try:
        padded = b64 + "=" * (-len(b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return UserSession(
            uid=str(payload["uid"]),
            email=str(payload["email"]),
            display_name=str(payload["display_name"]),
            role=UserRole(payload["role"]),
            auth_mode="demo",
        )
    except Exception:
        return None


async def get_current_user(
    authorization: Optional[str] = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> UserSession:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Provide a valid Bearer token.",
        )
    token = authorization.split(" ", 1)[1].strip()
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Empty authentication token.",
        )

    # 1. Try Firebase Authentication if configured
    fb_auth = _get_firebase_auth(settings)
    if fb_auth is not None and not token.startswith("demo."):
        try:
            decoded = fb_auth.verify_id_token(token)
            role_str = decoded.get("role", UserRole.VIEWER.value)
            try:
                role = UserRole(role_str)
            except ValueError:
                role = UserRole.VIEWER
            return UserSession(
                uid=decoded["uid"],
                email=decoded.get("email", "firebase-user@disaster.ai"),
                display_name=decoded.get("name", decoded.get("email", "Responder")),
                role=role,
                auth_mode="firebase",
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired Firebase ID token.",
            ) from exc

    # 2. Try Demo RBAC token if enabled
    demo_user = verify_demo_token(token, settings)
    if demo_user is not None:
        return demo_user

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token.",
    )


def require_roles(allowed_roles: Iterable[UserRole]) -> Callable:
    allowed_set = {r.value for r in allowed_roles}

    async def _role_checker(user: UserSession = Depends(get_current_user)) -> UserSession:
        if user.role.value not in allowed_set:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role.value}' is not authorized for this action.",
            )
        return user

    return _role_checker
