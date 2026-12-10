"""Citizen (public user) accounts: register, sign in, and who-am-I.

Signed-in citizens' conversations are stored under user_id "user:<id>" so they follow the account
across browsers and devices. Conversations started anonymously in this browser are moved into the
account when the citizen registers or signs in (pass anonymous_user_id).
"""

import re
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.auth import (
    citizen_owner_id,
    create_access_token,
    hash_password,
    require_citizen,
    verify_password,
)
from backend.app.schemas import (
    CitizenAuthResponse,
    CitizenLoginRequest,
    CitizenRegisterRequest,
    CitizenUser,
)
from backend.rag.db import ChatSessionModel, CitizenUserModel, get_db

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _normalize_email(email: str) -> str:
    email = (email or "").strip().lower()
    if not _EMAIL_RE.match(email):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Enter a valid email address.")
    return email


def _claim_anonymous_sessions(db: Session, anonymous_user_id: str | None, citizen_id: str) -> None:
    # Only anonymous browser ids can be claimed, never another account's "user:..." history.
    if not anonymous_user_id or not anonymous_user_id.startswith("anon_"):
        return
    db.query(ChatSessionModel).filter(ChatSessionModel.user_id == anonymous_user_id).update(
        {ChatSessionModel.user_id: citizen_owner_id(citizen_id)}, synchronize_session=False
    )


def _auth_response(user: CitizenUserModel) -> CitizenAuthResponse:
    token, expires_in = create_access_token(user.id, role="citizen")
    return CitizenAuthResponse(
        access_token=token,
        expires_in=expires_in,
        user=CitizenUser(id=user.id, name=user.name, email=user.email),
    )


@router.post("/register", response_model=CitizenAuthResponse, status_code=status.HTTP_201_CREATED)
def register(req: CitizenRegisterRequest, db: Session = Depends(get_db)):
    email = _normalize_email(req.email)
    name = req.name.strip()
    if not name:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Enter your name.")
    if db.query(CitizenUserModel).filter(CitizenUserModel.email == email).first():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists. Please sign in instead.",
        )
    user = CitizenUserModel(
        id=f"cit_{uuid.uuid4().hex[:16]}",
        email=email,
        name=name,
        password_hash=hash_password(req.password),
    )
    db.add(user)
    _claim_anonymous_sessions(db, req.anonymous_user_id, user.id)
    db.commit()
    return _auth_response(user)


@router.post("/login", response_model=CitizenAuthResponse)
def login(req: CitizenLoginRequest, db: Session = Depends(get_db)):
    email = (req.email or "").strip().lower()
    user = db.query(CitizenUserModel).filter(CitizenUserModel.email == email).first()
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Incorrect email or password.")
    _claim_anonymous_sessions(db, req.anonymous_user_id, user.id)
    db.commit()
    return _auth_response(user)


@router.get("/me", response_model=CitizenUser)
def me(citizen_id: str = Depends(require_citizen), db: Session = Depends(get_db)):
    user = db.query(CitizenUserModel).filter(CitizenUserModel.id == citizen_id).first()
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Account no longer exists.")
    return CitizenUser(id=user.id, name=user.name, email=user.email)
