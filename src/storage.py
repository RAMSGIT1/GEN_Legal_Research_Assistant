"""Local, single-user chat persistence. API keys are never stored here."""
import json
import sqlite3
import uuid
from pathlib import Path
from datetime import datetime, timezone


def connect(path='data/chats.sqlite3'):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute('CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, title TEXT, created TEXT, updated TEXT, messages TEXT NOT NULL)')
    return db


def new_chat(path='data/chats.sqlite3'):
    cid = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    with connect(path) as db:
        db.execute('INSERT INTO chats VALUES (?, ?, ?, ?, ?)', (cid, 'New chat', now, now, '[]'))
    return cid


def save_chat(cid, messages, path='data/chats.sqlite3'):
    title = next((m['content'][:60] for m in messages if m['role'] == 'user'), 'New chat')
    with connect(path) as db:
        db.execute('UPDATE chats SET title=?, updated=?, messages=? WHERE id=?',
            (title, datetime.now(timezone.utc).isoformat(), json.dumps(messages), cid))


def list_chats(path='data/chats.sqlite3'):
    with connect(path) as db:
        return db.execute('SELECT id, title, updated FROM chats ORDER BY updated DESC').fetchall()


def load_chat(cid, path='data/chats.sqlite3'):
    with connect(path) as db:
        row = db.execute('SELECT messages FROM chats WHERE id=?', (cid,)).fetchone()
    return json.loads(row[0]) if row else []


def delete_chat(cid, path='data/chats.sqlite3'):
    with connect(path) as db:
        db.execute('DELETE FROM chats WHERE id=?', (cid,))
