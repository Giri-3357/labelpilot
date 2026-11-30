"""SQLite persistence layer (no ORM, keeps dependencies small and the schema explicit)."""
import json
import os
import sqlite3
import threading
from contextlib import contextmanager

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "data"))
DB_PATH = os.path.join(DATA_DIR, "labelpilot.db")
_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    classes TEXT NOT NULL DEFAULT '[]',      -- JSON list of class names
    label_map TEXT NOT NULL DEFAULT '{}',    -- JSON {model_label: project_class}
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    path TEXT NOT NULL,
    width INTEGER, height INTEGER,
    status TEXT NOT NULL DEFAULT 'new',      -- new | in_progress | done
    uncertainty REAL,                        -- 1 - mean confidence of last prediction (active-learning queue)
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    type TEXT NOT NULL DEFAULT 'bbox',       -- bbox | polygon
    bbox TEXT NOT NULL,                      -- JSON [x, y, w, h] in pixels
    points TEXT,                             -- JSON [[x,y],...] for polygons
    source TEXT NOT NULL DEFAULT 'manual',   -- manual | yolo | sam | yolo_edited | sam_edited
    score REAL,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    mode TEXT NOT NULL,                      -- manual | assisted
    duration_s REAL NOT NULL,
    n_actions INTEGER DEFAULT 0,             -- every click/drag/keypress that changed annotations
    n_created INTEGER DEFAULT 0,
    n_edited INTEGER DEFAULT 0,
    n_deleted INTEGER DEFAULT 0,
    n_accepted INTEGER DEFAULT 0,            -- AI suggestions accepted without change
    n_suggestions INTEGER DEFAULT 0,
    n_final INTEGER DEFAULT 0,               -- objects in the saved result
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_img_proj ON images(project_id);
CREATE INDEX IF NOT EXISTS idx_ann_img ON annotations(image_id);
"""


def init_db():
    os.makedirs(DATA_DIR, exist_ok=True)
    with connect() as c:
        c.executescript(SCHEMA)


@contextmanager
def connect():
    with _lock:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()


def row_to_dict(row, json_fields=()):
    if row is None:
        return None
    d = dict(row)
    for f in json_fields:
        if d.get(f) is not None:
            d[f] = json.loads(d[f])
    return d
