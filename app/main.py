from pathlib import Path
import os
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field
from .model import predict,get_model,evaluate
from .monitor import record,feedback,stats
ROOT=Path(__file__).resolve().parents[1]
app=FastAPI(title="Ticket Triage ML",version="1.0")
def db():return os.getenv("TELEMETRY_DB",str(ROOT/".runtime/telemetry.sqlite"))
class Ticket(BaseModel):
    text:str=Field(min_length=3,max_length=1500)
class Feedback(BaseModel):
    label:str
@app.get("/")
def home():return FileResponse(ROOT/"app/index.html")
@app.get("/health")
def health():return {"status":"ok","labels":list(get_model().classes_)}
@app.post("/predict")
def classify(ticket:Ticket):
    r=predict(ticket.text)
    r["id"]=record(db(),r)
    return r
@app.post("/feedback/{id}")
def review(id:int,value:Feedback):
    if value.label not in get_model().classes_:raise HTTPException(422,"Unknown label")
    if not feedback(db(),id,value.label):raise HTTPException(404,"Prediction not found")
    return {"status":"recorded"}
@app.get("/metrics")
def metrics():return stats(db())
@app.get("/benchmark")
def benchmark():
    r=evaluate()
    return {k:r[k] for k in ("accuracy","macro_f1","coverage","accuracy_on_routed","test_rows","train_rows","model")}
