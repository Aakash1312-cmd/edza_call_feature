import os
import json
import asyncio
import logging
import wave
import base64
from datetime import datetime

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, Form, Depends
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.sessions import SessionMiddleware
from starlette.websockets import WebSocketState

# Import master settings and utilities
from config import settings
from utils.gcs_utils import upload_to_gcs

# Import Google Gemini SDK
from google import genai
from google.genai import types

# --- BASIC CONFIGURATION ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
os.makedirs(settings.RECORDINGS_DIR, exist_ok=True)

# --- FASTAPI APP SETUP ---
app = FastAPI(title="Edza AI Secure Server")

app.add_middleware(SessionMiddleware, secret_key=settings.APP_SECRET_KEY.get_secret_value())
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- USER AUTHENTICATION ---
def load_users():
    with open("users.json", "r") as f:
        return json.load(f)

users_db = load_users()

# --- GEMINI CLIENT SETUP ---
try:
    client = genai.Client(api_key=settings.GEMINI_API_KEY.get_secret_value())
except Exception as e:
    logging.fatal(f"Could not initialize Gemini Client. Check API Key. Error: {e}")
    client = None
    exit(1)

# --- HTTP ROUTES (LOGIN, LOGOUT) ---
@app.post("/login")
async def login(request: Request, username: str = Form(...), password: str = Form(...)):
    if username in users_db and users_db[username] == password:
        request.session["username"] = username
        logging.info(f"User '{username}' logged in successfully.")
        return JSONResponse(content={"message": "Login successful"}, status_code=200)
    logging.warning(f"Failed login attempt for username: '{username}'.")
    return JSONResponse(content={"message": "Invalid credentials"}, status_code=401)

@app.get("/logout")
async def logout(request: Request):
    username = request.session.pop("username", None)
    if username:
        logging.info(f"User '{username}' logged out.")
    return JSONResponse(content={"message": "Logout successful"})

@app.get("/")
async def root(request: Request):
    if "username" in request.session:
        return JSONResponse(content={"message": f"Welcome {request.session['username']}. You are logged in."})
    return JSONResponse(content={"message": "Welcome. Please login to use the services."})

# --- AI CALL WEBSOCKET ENDPOINT (AUTHENTICATED) ---
@app.websocket("/ws-ai")
async def websocket_endpoint(websocket: WebSocket):
    if "username" not in websocket.session:
        logging.warning("Unauthorized WebSocket connection attempt. Closing.")
        await websocket.close(code=1008)
        return

    username = websocket.session["username"]
    await websocket.accept()
    logging.info(f"Authenticated WebSocket connection accepted for user '{username}' from: {websocket.client}")

    # This outer try/except handles the client disconnecting unexpectedly.
    try:
        # Initial handshake
        message = await websocket.receive_json()
        if message.get("type") != "start_call":
            logging.warning(f"Expected 'start_call' signal, but got {message}. Closing.")
            return

        logging.info(f"Received start_call signal from '{username}'. Initializing Gemini Live session.")
        session_id = f"{username}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        blob_folder = f"calls/{datetime.now().strftime('%Y/%m/%d')}/{session_id}/" if settings.GCS_BUCKET_NAME else None
        
        user_wav_path = os.path.join(settings.RECORDINGS_DIR, f"{session_id}_user.wav")
        gemini_wav_path = os.path.join(settings.RECORDINGS_DIR, f"{session_id}_gemini.wav")

        user_wav_writer = wave.open(user_wav_path, 'wb')
        user_wav_writer.setnchannels(1); user_wav_writer.setsampwidth(2); user_wav_writer.setframerate(16000)
        
        gemini_wav_writer = wave.open(gemini_wav_path, 'wb')
        gemini_wav_writer.setnchannels(1); gemini_wav_writer.setsampwidth(2); gemini_wav_writer.setframerate(24000)

        # This inner try/finally ensures resources are cleaned up after the Gemini session.
        try:
            live_config = types.LiveConnectConfig(
                response_modalities=["AUDIO"], speech_config=types.SpeechConfig(language_code=settings.LANGUAGE_CODE),
                output_audio_transcription={}, system_instruction=settings.SYSTEM_PROMPT,
                realtime_input_config=types.RealtimeInputConfig(automatic_activity_detection=types.AutomaticActivityDetection(silence_duration_ms=1000, prefix_padding_ms=100)),
            )

            async with client.aio.live.connect(model=settings.GEMINI_MODEL, config=live_config) as session:
                logging.info(f"Gemini Live session started for user '{username}' with model {settings.GEMINI_MODEL}.")
                
                async def handle_user_input_task():
                    try:
                        while True:
                            message = await websocket.receive()
                            if "bytes" in message:
                                data = message["bytes"]
                                user_wav_writer.writeframes(data)
                                await session.send(input={"data": base64.b64encode(data).decode('utf-8'), "mime_type": "audio/pcm;rate=16000"})
                            elif "text" in message:
                                control_msg = json.loads(message["text"])
                                if control_msg.get("type") == "video_frame":
                                    await session.send(input={"data": control_msg["payload"], "mime_type": "image/jpeg"})
                    except (WebSocketDisconnect, RuntimeError):
                        logging.info("Input task: Client disconnected or connection closed.")

                async def receive_responses_task():
                    try:
                        async for response in session.receive():
                            if hasattr(response, 'user_utterance') and (ut := response.user_utterance) and (uat := ut.output_transcription) and uat.text:
                                await websocket.send_json({"type": "user_transcript", "text": uat.text.strip()})
                            if response.data:
                                gemini_wav_writer.writeframes(response.data)
                                await websocket.send_bytes(response.data)
                            if (sc := response.server_content) and (oat := sc.output_transcription) and oat.text:
                                await websocket.send_json({"type": "gemini_chunk", "text": oat.text})
                    except (WebSocketDisconnect, RuntimeError):
                        logging.info("Response task: Client disconnected or connection closed.")
                
                send_task = asyncio.create_task(handle_user_input_task())
                receive_task = asyncio.create_task(receive_responses_task())

                # Wait for either task to complete
                done, pending = await asyncio.wait([send_task, receive_task], return_when=asyncio.FIRST_COMPLETED)
                # Clean up the other task
                for task in pending:
                    task.cancel()

        finally:
            logging.info(f"Gemini session for '{username}' ended. Cleaning up resources.")
            user_wav_writer.close()
            gemini_wav_writer.close()

            if blob_folder:
                if upload_to_gcs(user_wav_path, f"{blob_folder}user.wav"): os.remove(user_wav_path)
                if upload_to_gcs(gemini_wav_path, f"{blob_folder}gemini.wav"): os.remove(gemini_wav_path)
            
            # Gracefully try to send the final message
            try:
                # Check state before sending to prevent error on already closed socket
                if websocket.application_state != WebSocketState.DISCONNECTED:
                    await websocket.send_json({"type": "call_ended"})
            except RuntimeError as e:
                logging.warning(f"Could not send 'call_ended' signal (socket already closed): {e}")

    except WebSocketDisconnect:
        logging.info(f"WebSocket connection closed by client: {websocket.client}")
    finally:
        logging.info(f"Closing WebSocket connection scope for user '{username}'.")


# --- SERVER RUNNER ---
if __name__ == "__main__":
    logging.info(f"Starting server on http://{settings.SERVER_HOST}:{settings.SERVER_PORT}")
    uvicorn.run(
        "app:app",
        host=settings.SERVER_HOST,
        port=settings.SERVER_PORT,
        reload=True
    )