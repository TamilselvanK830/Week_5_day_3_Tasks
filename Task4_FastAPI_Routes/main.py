from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
app = FastAPI(
    title="Chat API",
    description="FastAPI Routes and Pydantic Models",
    version="1.0"
)

class ChatRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=2000
    )


class ChatResponse(BaseModel):

    session_id: str
    message: str
    reply: str

sessions = {}

@app.get("/sessions/{session_id}")
def get_session(session_id: str):

    if session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail="Session not found"
        )

    return {
        "session_id": session_id,
        "messages": sessions[session_id]
    }
@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    request_data = request.model_dump()

    validated_request = ChatRequest.model_validate(request_data)

    user_message = validated_request.message

    session_id = "session_001"

    if session_id not in sessions:
        sessions[session_id] = []

    assistant_reply = (
        "Your message was received successfully: "
        + user_message
    )

    sessions[session_id].append({
        "user": user_message,
        "assistant": assistant_reply
    })

    response = ChatResponse(
        session_id=session_id,
        message=user_message,
        reply=assistant_reply
    )

    return response.model_dump()

@app.get("/")
def home():

    return {
        "message": "Welcome to the Chat API",
        "docs": "/docs"
    }