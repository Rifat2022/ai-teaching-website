# System/Standard Library
import sys
import types
import os
import logging
from io import BytesIO
from typing import List, Dict

# Core Dependencies
import numpy as np
import torch  # Must come before whisper/TTS
import soundfile as sf
import librosa
import requests

# Audio/AI Libraries
import whisper  # Requires torch first
from TTS.api import TTS  # Requires torch first

# FastAPI
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from importlib.metadata import version

# Initialize logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Configuration ---
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3"

# --- Models ---
class ConversationRequest(BaseModel):
    topic: str
    messages: List[Dict[str, str]]
    user_message: str

class TopicRequest(BaseModel):
    topic: str


def initialize_tts():
    """Initialize with English-only models"""
    os.environ["TTS_LANG"] = "en"  # Force English-only mode
    return TTS(
        model_name="tts_models/en/ljspeech/glow-tts",
        progress_bar=False,
        gpu=False
    )

@app.on_event("startup")
async def startup():
    try:
        # Preload with cleanup
        if hasattr(app.state, 'whisper_model'):
            del app.state.whisper_model
        if hasattr(app.state, 'tts'):
            del app.state.tts
            
        app.state.whisper_model = whisper.load_model("tiny.en")
        app.state.tts = initialize_tts() 
    except Exception as e:
        logger.critical(f"Startup failed: {str(e)}", exc_info=True)
        raise

@app.get("/health")
async def health_check():
    return {
        "whisper_ready": hasattr(app, 'state') and hasattr(app.state, 'whisper_model'),
        "tts_ready": hasattr(app, 'state') and hasattr(app.state, 'tts'),
        "dependencies": {
            "whisper": whisper.__version__,
            "tts": version('tts'),  # Package name as installed in pip
            "torch": torch.__version__
        }
    }

# --- Core API Endpoints ---
def call_ollama(messages: List[Dict[str, str]]) -> str:
    """Call Ollama chat endpoint"""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "messages": messages,
                "stream": False
            },
            timeout=30
        )
        response.raise_for_status()
        return response.json()["message"]["content"]
    except requests.exceptions.RequestException as e:
        logger.error(f"Ollama API error: {str(e)}")
        raise HTTPException(502, "Ollama service unavailable")
    except Exception as e:
        logger.error(f"Ollama processing error: {str(e)}")
        raise HTTPException(500, "Internal server error")

@app.post("/api/stt")
async def speech_to_text(audio: UploadFile = File(...)):
    try:
        audio_bytes = await audio.read()
        with BytesIO(audio_bytes) as audio_io:
            # Add resampling for consistent input
            audio_array, sr = librosa.load(audio_io, sr=None)
            if sr != 16000:
                audio_array = librosa.resample(audio_array, orig_sr=sr, target_sr=16000)
            result = app.state.whisper_model.transcribe(audio_array)
            return {"text": result["text"].strip() or "[No speech detected]"}
    except Exception as e:
        logger.error(f"STT Error: {str(e)}", exc_info=True)
        raise HTTPException(500, "Audio processing failed")

@app.post("/api/tts")
async def text_to_speech(request: Dict[str, str]):
    """Convert text to speech"""
    try:
        if len(request["text"]) > 500:
            raise HTTPException(400, "Text too long (max 500 chars)")
        
        wav_io = BytesIO()
        app.state.tts.tts_to_file(
            text=request["text"],
            file_path=wav_io,
            speaker=app.state.tts.speakers[0] if hasattr(app.state.tts, 'speakers') else None
        )
        wav_io.seek(0)
        return StreamingResponse(wav_io, media_type="audio/wav")
        
    except Exception as e:
        logger.error(f"TTS failed: {str(e)}")
        raise HTTPException(500, f"Speech synthesis failed: {str(e)}")

# --- Chat Endpoints ---
@app.post("/api/start_conversation")
async def start_conversation(request: TopicRequest):
    """Start new conversation"""
    try:
        messages = [
            {
                "role": "system",
                "content": f"""You are a helpful AI tutor specializing in {request.topic}. 
                Rules:
                1. Ask questions about {request.topic}
                2. Provide corrections to user sentences
                3. Keep responses under 3 sentences"""
            },
            {
                "role": "user",
                "content": f"Start by asking an engaging question about {request.topic}."
            }
        ]
        
        response = call_ollama(messages)
        return {
            "message": response,
            "messages": [{"role": "assistant", "content": response}]
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Conversation start failed: {str(e)}")
        raise HTTPException(500, "Failed to start conversation")

@app.post("/api/continue_conversation")
async def continue_conversation(request: ConversationRequest):
    """Continue existing conversation"""
    try:
        if not request.messages:
            raise HTTPException(400, "Message history required")
        
        system_prompt = {
            "role": "system",
            "content": f"""You are a tutor discussing {request.topic}.
            Rules:
            - Correct user mistakes with: [Correction]: ...
            - Keep responses under 3 sentences
            - Be polite and educational"""
        }
        
        messages = [system_prompt] + [
            {"role": msg["role"], "content": msg["content"]}
            for msg in request.messages
        ] + [
            {"role": "user", "content": request.user_message}
        ]
        
        response = call_ollama(messages)
        return {
            "message": response,
            "messages": request.messages + [
                {"role": "user", "content": request.user_message},
                {"role": "assistant", "content": response}
            ]
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Conversation continuation failed: {str(e)}")
        raise HTTPException(500, "Failed to continue conversation")

@app.post("/api/voice-chat")
async def voice_chat(audio: UploadFile = File(...)):
    """Complete voice chat cycle (STT → LLM → TTS)"""
    try:
        # STT
        stt_result = await speech_to_text(audio)
        if not stt_result["text"].strip() or stt_result["text"] == "[No speech detected]":
            raise HTTPException(400, "No speech detected in audio")
        
        # LLM Processing
        llm_response = await continue_conversation(
            ConversationRequest(
                topic="general",
                messages=[],
                user_message=stt_result["text"]
            )
        )
        
        # TTS
        return await text_to_speech({"text": llm_response["message"]})
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Voice chat failed: {str(e)}")
        raise HTTPException(500, "Voice chat processing failed")

# --- Main ---
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")