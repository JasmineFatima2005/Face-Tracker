import sqlite3
from datetime import datetime

class VisitorLogger:
    def __init__(self, db_path="database/visitors.db"):
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        self.cursor.execute('''CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            visitor_id INTEGER,
            event TEXT,
            timestamp TEXT,
            image_path TEXT
        )''')
        self.conn.commit()

    def log_event(self, visitor_id, event, image_path):
        timestamp = datetime.now().isoformat()
        self.cursor.execute("INSERT INTO logs (visitor_id, event, timestamp, image_path) VALUES (?, ?, ?, ?)",
                            (visitor_id, event, timestamp, image_path))
        self.conn.commit()