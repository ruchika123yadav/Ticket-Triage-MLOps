"""Privacy-conscious prediction telemetry and optional human feedback."""
import sqlite3
from pathlib import Path
def connect(path):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(path);db.row_factory=sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS telemetry(
        id INTEGER PRIMARY KEY, route TEXT NOT NULL, predicted TEXT NOT NULL,
        confidence REAL NOT NULL, version TEXT NOT NULL, feedback TEXT,
        timestamp TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
    return db
def record(path,result):
    with connect(path) as db:
        return db.execute("INSERT INTO telemetry(route,predicted,confidence,version) VALUES (?,?,?,?)",
            (result["route"],result["candidates"][0]["intent"],result["confidence"],result["model_version"])).lastrowid
def feedback(path,id,label):
    with connect(path) as db:
        return db.execute("UPDATE telemetry SET feedback=? WHERE id=?",(label,id)).rowcount
def stats(path):
    with connect(path) as db:
        r=db.execute("""SELECT COUNT(*) AS requests,
                 SUM(route='human_review') AS reviews, AVG(confidence) AS avg_confidence,
                 COUNT(feedback) AS feedback_count,
                 SUM(CASE WHEN feedback IS NOT NULL THEN feedback=predicted END) AS feedback_correct
                 FROM telemetry""").fetchone()
        return {"requests":r["requests"],"review_rate":round((r["reviews"] or 0)/r["requests"],4) if r["requests"] else None,
                "average_confidence":round(r["avg_confidence"],4) if r["avg_confidence"] is not None else None,
                "feedback_count":r["feedback_count"],
                "feedback_accuracy":round((r["feedback_correct"] or 0)/r["feedback_count"],4) if r["feedback_count"] else None}
