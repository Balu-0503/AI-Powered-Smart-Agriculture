"""Add secure user accounts and per-user scan history to an existing Flask API.

Integration in your existing app.py:
    from auth_backend import register_auth_routes
    app.config['SECRET_KEY'] = os.environ['FLASK_SECRET_KEY']
    register_auth_routes(app)

The module uses only Python's standard library plus Flask/Werkzeug (already
installed with Flask). SQLite data is stored in instance/plant_users.sqlite3.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from functools import wraps

from flask import jsonify, request, session
from werkzeug.security import generate_password_hash, check_password_hash


def register_auth_routes(app):
    """Register authentication and account-history routes on an existing Flask app."""
    app.config.setdefault("SECRET_KEY", os.environ.get("FLASK_SECRET_KEY", "dev-only-change-this-secret"))
    app.config.setdefault("SESSION_COOKIE_HTTPONLY", True)
    app.config.setdefault("SESSION_COOKIE_SAMESITE", "Lax")
    app.config.setdefault("SESSION_COOKIE_SECURE", os.environ.get("COOKIE_SECURE", "0") == "1")
    app.config.setdefault("PERMANENT_SESSION_LIFETIME", 60 * 60 * 24 * 7)

    instance_dir = Path(app.instance_path)
    instance_dir.mkdir(parents=True, exist_ok=True)
    db_path = Path(os.environ.get("PLANT_AUTH_DB", str(instance_dir / "plant_users.sqlite3")))
    db_path.parent.mkdir(parents=True, exist_ok=True)

    def connect():
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db():
        with connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                created_at TEXT NOT NULL
            )""")
            conn.execute("""CREATE TABLE IF NOT EXISTS scan_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                record_id TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(user_id, record_id),
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_scan_history_user ON scan_history(user_id)")

            # Optional administrator bootstrap. Set both environment variables;
            # no insecure default administrator password is created.
            admin_email = os.environ.get("ADMIN_EMAIL", "").strip().lower()
            admin_password = os.environ.get("ADMIN_PASSWORD", "")
            if admin_email and admin_password:
                conn.execute(
                    "INSERT OR IGNORE INTO users(name,email,password_hash,role,created_at) VALUES(?,?,?,?,?)",
                    (os.environ.get("ADMIN_NAME", "System Administrator"), admin_email,
                     generate_password_hash(admin_password), "admin", datetime.now(timezone.utc).isoformat())
                )

    init_db()

    def user_public(row):
        return {"id": row["id"], "name": row["name"], "email": row["email"], "role": row["role"]}

    def current_user_row():
        uid = session.get("user_id")
        if not uid:
            return None
        with connect() as conn:
            return conn.execute("SELECT id,name,email,role FROM users WHERE id=?", (uid,)).fetchone()

    def login_required(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            if request.method == "OPTIONS":
                return ("", 204)
            if not current_user_row():
                return jsonify({"status": "error", "message": "Please sign in to access this feature."}), 401
            return fn(*args, **kwargs)
        return wrapped

    @app.after_request
    def auth_cors_headers(response):
        # Local frontend may run on a different port via VS Code Live Server.
        origin = request.headers.get("Origin", "")
        if re.match(r"^https?://(localhost|127\.0\.0\.1):\d+$", origin):
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Credentials"] = "true"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
            response.headers["Vary"] = "Origin"
        return response

    @app.route("/api/auth/register", methods=["POST", "OPTIONS"])
    def auth_register():
        if request.method == "OPTIONS":
            return ("", 204)
        data = request.get_json(silent=True) or {}
        name = str(data.get("name", "")).strip()
        email = str(data.get("email", "")).strip().lower()
        password = str(data.get("password", ""))
        if len(name) < 2 or len(name) > 80:
            return jsonify({"status": "error", "message": "Enter a name between 2 and 80 characters."}), 400
        if len(email) > 254 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
            return jsonify({"status": "error", "message": "Enter a valid email address."}), 400
        if len(password) < 8 or len(password) > 128:
            return jsonify({"status": "error", "message": "Password must contain at least 8 characters."}), 400
        try:
            with connect() as conn:
                cur = conn.execute(
                    "INSERT INTO users(name,email,password_hash,role,created_at) VALUES(?,?,?,?,?)",
                    (name, email, generate_password_hash(password), "user", datetime.now(timezone.utc).isoformat())
                )
                uid = cur.lastrowid
                row = conn.execute("SELECT id,name,email,role FROM users WHERE id=?", (uid,)).fetchone()
        except sqlite3.IntegrityError:
            return jsonify({"status": "error", "message": "An account with this email already exists. Please sign in."}), 409
        session.clear()
        session["user_id"] = row["id"]
        session.permanent = True
        return jsonify({"status": "success", "user": user_public(row)}), 201

    @app.route("/api/auth/login", methods=["POST", "OPTIONS"])
    def auth_login():
        if request.method == "OPTIONS":
            return ("", 204)
        data = request.get_json(silent=True) or {}
        email = str(data.get("email", "")).strip().lower()
        password = str(data.get("password", ""))
        with connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if not row or not check_password_hash(row["password_hash"], password):
            return jsonify({"status": "error", "message": "Incorrect email or password."}), 401
        session.clear()
        session["user_id"] = row["id"]
        session.permanent = True
        return jsonify({"status": "success", "user": user_public(row)})

    @app.route("/api/auth/me", methods=["GET", "OPTIONS"])
    def auth_me():
        if request.method == "OPTIONS":
            return ("", 204)
        row = current_user_row()
        if not row:
            return jsonify({"status": "success", "user": None})
        return jsonify({"status": "success", "user": user_public(row)})

    @app.route("/api/auth/logout", methods=["POST", "OPTIONS"])
    def auth_logout():
        if request.method == "OPTIONS":
            return ("", 204)
        session.clear()
        return jsonify({"status": "success", "message": "Signed out."})

    @app.route("/api/history", methods=["GET", "POST", "DELETE", "OPTIONS"])
    @login_required
    def account_history():
        if request.method == "OPTIONS":
            return ("", 204)
        row = current_user_row()
        uid = row["id"]
        if request.method == "GET":
            with connect() as conn:
                records = conn.execute(
                    "SELECT payload FROM scan_history WHERE user_id=? ORDER BY id DESC", (uid,)
                ).fetchall()
            return jsonify({"status": "success", "records": [json.loads(r["payload"]) for r in records]})
        if request.method == "DELETE":
            with connect() as conn:
                conn.execute("DELETE FROM scan_history WHERE user_id=?", (uid,))
            return jsonify({"status": "success", "message": "Your scan history was cleared."})

        record = request.get_json(silent=True) or {}
        record_id = str(record.get("id", "")).strip()
        if not record_id:
            return jsonify({"status": "error", "message": "A scan record ID is required."}), 400
        # Store only the current user's record. Passwords and session data are never part of this payload.
        payload = json.dumps(record, ensure_ascii=False)
        with connect() as conn:
            conn.execute(
                "INSERT INTO scan_history(user_id,record_id,payload,created_at) VALUES(?,?,?,?) "
                "ON CONFLICT(user_id,record_id) DO UPDATE SET payload=excluded.payload, created_at=excluded.created_at",
                (uid, record_id, payload, datetime.now(timezone.utc).isoformat())
            )
        return jsonify({"status": "success", "message": "Scan saved to your account history."}), 201

    @app.route("/api/history/<path:record_id>", methods=["DELETE", "OPTIONS"])
    @login_required
    def delete_account_history_record(record_id):
        if request.method == "OPTIONS":
            return ("", 204)
        uid = current_user_row()["id"]
        with connect() as conn:
            conn.execute("DELETE FROM scan_history WHERE user_id=? AND record_id=?", (uid, record_id))
        return jsonify({"status": "success", "message": "Scan record deleted."})

    app.logger.info("Plant user authentication enabled. SQLite database: %s", db_path)
