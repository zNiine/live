"""
trackman/auth.py

Session-based authentication Blueprint.

Endpoints
---------
GET  /api/auth/status      — returns {authenticated, username}
POST /api/auth/login       — {username, password} → sets session
POST /api/auth/logout      — clears session
POST /api/auth/register    — {username, password, referral_code} → creates user
"""

import logging
from flask import Blueprint, jsonify, request, session
from werkzeug.security import check_password_hash, generate_password_hash

from .db import get_conn

logger = logging.getLogger(__name__)

auth_bp = Blueprint("auth", __name__)


@auth_bp.get("/api/auth/status")
def auth_status():
    return jsonify({
        "authenticated": bool(session.get("user_id")),
        "username":      session.get("username"),
    })


@auth_bp.post("/api/auth/login")
def auth_login():
    data     = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    if not username or not password:
        return jsonify({"error": "Username and password required"}), 400

    conn = get_conn()
    try:
        row = conn.execute(
            "SELECT id, username, password_hash FROM users WHERE username = ?",
            (username,)
        ).fetchone()
        if not row or not check_password_hash(row["password_hash"], password):
            return jsonify({"error": "Invalid username or password"}), 401
        session["user_id"]  = row["id"]
        session["username"] = row["username"]
        return jsonify({"ok": True, "username": row["username"]})
    finally:
        conn.close()


@auth_bp.post("/api/auth/logout")
def auth_logout():
    session.clear()
    return jsonify({"ok": True})


@auth_bp.post("/api/auth/register")
def auth_register():
    data          = request.get_json(silent=True) or {}
    username      = (data.get("username")     or "").strip()
    password      = data.get("password")      or ""
    referral_code = (data.get("referral_code") or "").strip().upper()

    if not username or not password or not referral_code:
        return jsonify({"error": "Username, password, and referral code are all required"}), 400
    if len(username) < 3:
        return jsonify({"error": "Username must be at least 3 characters"}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters"}), 400

    conn = get_conn()
    try:
        # Validate referral code
        ref = conn.execute(
            "SELECT id, used_by FROM referral_codes WHERE code = ?",
            (referral_code,)
        ).fetchone()
        if not ref:
            return jsonify({"error": "Invalid referral code"}), 400
        if ref["used_by"]:
            return jsonify({"error": "That referral code has already been used"}), 400

        # Username uniqueness
        if conn.execute(
            "SELECT 1 FROM users WHERE username = ?", (username,)
        ).fetchone():
            return jsonify({"error": "Username already taken"}), 400

        # Create user
        pw_hash = generate_password_hash(password)
        conn.execute(
            "INSERT INTO users (username, password_hash, referral_code_used, created_at) "
            "VALUES (?, ?, ?, datetime('now'))",
            (username, pw_hash, referral_code)
        )
        # Mark referral code used
        conn.execute(
            "UPDATE referral_codes SET used_by = ?, used_at = datetime('now') WHERE code = ?",
            (username, referral_code)
        )
        conn.commit()

        user_id = conn.execute(
            "SELECT id FROM users WHERE username = ?", (username,)
        ).fetchone()["id"]
        session["user_id"]  = user_id
        session["username"] = username
        logger.info("New user registered: %s (referral=%s)", username, referral_code)
        return jsonify({"ok": True, "username": username})
    finally:
        conn.close()
