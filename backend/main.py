from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock
from uuid import UUID
from typing import Literal
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command
from langchain_core.messages import HumanMessage
from .graph import build_graph
from .privacy import sanitize
ROOT=Path(__file__).resolve().parents[1]
load_dotenv(ROOT/'.env')
lock=RLock()
@asynccontextmanager
async def lifespan(app):
    with SqliteSaver.from_conn_string(str(ROOT/'checkpoints.db')) as cp, SqliteStore.from_conn_string(str(ROOT/'memory.db')) as store:
        store.setup()
        app.state.graph=build_graph(cp,store)
        yield
app=FastAPI(lifespan=lifespan)
class Chat(BaseModel):
    message: str=Field(min_length=1,max_length=4000)
class Decision(BaseModel):
    action: Literal['approve','reject','revise']
    feedback: str=''
    edited: str=''
def config(thread): return {'configurable':{'thread_id':str(thread)},'recursion_limit':40}
def snapshot(thread):
    s=app.state.graph.get_state(config(thread)); v=s.values
    pending=next((i.value for t in s.tasks for i in t.interrupts),None)
    return {'messages':[{'role':m.type,'content':m.content} for m in v.get('messages',[])], 'pending':pending,'status':'pending' if pending else v.get('status','new')}
@app.get('/api/chat/{thread}')
def history(thread:UUID):
    with lock: return snapshot(thread)
@app.post('/api/chat/{thread}')
def chat(thread:UUID,body:Chat):
    with lock:
        if snapshot(thread)['pending']: raise HTTPException(409,'Resolve pending approval first')
        app.state.graph.invoke({'messages':[HumanMessage(content=sanitize(body.message))],'customer_id':'demo'},config(thread))
        return snapshot(thread)
@app.post('/api/approval/{thread}')
def approve(thread:UUID,body:Decision):
    with lock:
        if not snapshot(thread)['pending']: raise HTTPException(409,'No pending approval')
        if body.action=='revise' and not body.feedback.strip(): raise HTTPException(422,'Feedback required')
        app.state.graph.invoke(Command(resume={"action": body.action, "feedback": sanitize(body.feedback), "edited": sanitize(body.edited)}),config(thread))
        return snapshot(thread)
if (ROOT/'frontend/dist').exists(): app.mount('/',StaticFiles(directory=ROOT/'frontend/dist',html=True),name='frontend')
