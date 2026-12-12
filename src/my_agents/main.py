"""FastAPI entry point: one WebSocket into the event bus and foreground session.

Run it with ``python -m my_agents.main`` or, without import side effects,
``uvicorn my_agents.main:create_app --factory``.
"""

import asyncio
import base64
import hashlib
import hmac
import json
import logging
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from socket import socket
from typing import Any, TypeGuard
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from my_agents.ag_ui import AgUIService
from my_agents.bus import (
    ApprovalRequestEvent,
    ApprovalResponseEvent,
    EventBus,
    UserMessageEvent,
)
from my_agents.config import Settings, load_settings
from my_agents.harness import HistoryError, HistoryStore, ResourceMeter, validate_chat_history
from my_agents.llm import LLMClient, OpenAICompatibleLLMClient
from my_agents.mcp import MCPEventsReceiver
from my_agents.memory import DailyConsolidation, Vault, VaultRole
from my_agents.sandbox import ApprovalGate, BashSandbox, CuaRunner, create_bash_sandbox
from my_agents.sessions import (
    AgentScheduler,
    BackgroundWorkerManager,
    ForegroundSession,
    HeartbeatMonitor,
    is_builtin_job,
)
from my_agents.voice import (
    AvatarController,
    AvatarExpression,
    CascadeVoicePipeline,
    ChatClientVoiceLLM,
    EnergyVAD,
    OpenAICompatibleSTT,
    OpenAICompatibleTTS,
    VADProvider,
    VoiceProviderRegistry,
    VoiceTurnResult,
)

_LOG = logging.getLogger(__name__)

_VOICE_PROVIDER_KEYS = ("llm_provider", "tts_provider", "stt_provider", "vad_provider")
_DEFAULT_PWA_DIST = Path(__file__).resolve().parents[2] / "pwa" / "dist"

_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>my-agents</title>
<style>
:root { color-scheme: light dark; --line: #8884; }
* { box-sizing: border-box; }
body {
  margin: 0; height: 100vh; display: flex; flex-direction: column;
  font: 15px/1.5 system-ui, sans-serif;
}
header {
  padding: .5rem 1rem; border-bottom: 1px solid var(--line);
  font-weight: 600;
}
#meter {
  padding: .25rem 1rem .5rem; border-bottom: 1px solid var(--line);
  font-size: 12px; font-variant-numeric: tabular-nums;
}
#bar { height: 4px; background: #8883; margin-top: .25rem; }
#fill { height: 100%; width: 0; background: #2a7; transition: width .2s; }
#log {
  flex: 1; overflow-y: auto; padding: 1rem;
  display: flex; flex-direction: column; gap: .5rem;
}
.msg {
  white-space: pre-wrap; overflow-wrap: anywhere; padding: .5rem .75rem;
  border-radius: .5rem; max-width: 90%;
}
.user { align-self: flex-end; background: #2a72; }
.assistant { align-self: flex-start; background: #8882; }
.tool, .error { font: 12px/1.4 ui-monospace, monospace; color: #888; }
.tool { align-self: stretch; }
.error { color: #c33; }
form {
  display: flex; gap: .5rem; padding: .75rem 1rem;
  border-top: 1px solid var(--line);
}
input { flex: 1; padding: .5rem .75rem; font: inherit; }
button { padding: .5rem 1rem; font: inherit; }
#voice {
  display: flex; gap: .75rem; align-items: center; padding: .5rem 1rem;
  border-bottom: 1px solid var(--line); flex-wrap: wrap;
}
#avatarCanvas {
  width: 180px; height: 100px; background: #8881; border-radius: .5rem;
}
#voice-controls {
  display: flex; gap: .5rem; align-items: center; flex-wrap: wrap;
  font-size: 12px;
}
#voice-controls label { display: flex; gap: .25rem; align-items: center; }
#voice-controls select, #voice-controls button {
  font: inherit; padding: .25rem .4rem;
}
</style>
</head>
<body>
<header>my-agents</header>
<div id="meter">
  <div id="meter-text">Context: 0/0 tokens | Cost: $0.0000 | Elapsed: 0.0s</div>
  <div id="bar"><div id="fill"></div></div>
</div>
<section id="voice">
  <canvas id="avatarCanvas" width="360" height="200"></canvas>
  <div id="voice-controls">
    <label>Avatar
      <select id="avatarFormat">
        <option value="live2d">Live2D</option>
        <option value="vrm">VRM</option>
      </select>
    </label>
    <label>LLM <select id="llmProvider"></select></label>
    <label>TTS <select id="ttsProvider"></select></label>
    <button id="micButton" type="button">Push to talk</button>
    <button id="stopButton" type="button">Stop</button>
  </div>
</section>
<div id="log"></div>
<form id="form">
  <input id="input" autocomplete="off" placeholder="Send a message" />
  <button>Send</button>
</form>
<script>
const logEl = document.getElementById("log");
const meterText = document.getElementById("meter-text");
const fill = document.getElementById("fill");
const input = document.getElementById("input");
const avatarCanvas = document.getElementById("avatarCanvas");
const avatarCtx = avatarCanvas.getContext("2d");
const avatarFormat = document.getElementById("avatarFormat");
const llmProvider = document.getElementById("llmProvider");
const ttsProvider = document.getElementById("ttsProvider");
const micButton = document.getElementById("micButton");
const stopButton = document.getElementById("stopButton");

// External Cubism / Three-VRM runtimes register a renderer or replace onFrame.
window.myAgentsAvatarBridge = {
  onFrame: null,
  renderers: {},
  registerRenderer(fmt, fn) {
    this.renderers[fmt] = fn;
  },
};

let currentAvatarFormat = avatarFormat.value;
let activeAudioSource = null;
let activeAudioElement = null;
let pendingAvatarTimers = [];
let queuedAvatarFrames = [];
let playbackStartMs = 0;
let playbackStarted = false;
let voiceSequenceActive = false;
let suppressPlayback = false;
let activeTurnSeq = 0;
let minAllowedTurnSeq = 0;

function add(kind, text) {
  const el = document.createElement("div");
  el.className = "msg " + kind;
  el.textContent = text;
  logEl.appendChild(el);
  logEl.scrollTop = logEl.scrollHeight;
  return el;
}

function addApproval(data) {
  const reason = data.reason ? " (" + data.reason + ")" : "";
  const el = add("tool", "Approval needed: " + data.action_summary + reason);
  const row = document.createElement("div");
  function decide(approved) {
    if (ws.readyState !== WebSocket.OPEN) {
      add("error", "socket is not connected");
      return;
    }
    ws.send(JSON.stringify({
      type: "approval_response",
      request_id: data.request_id,
      approved: approved,
    }));
    row.remove();
    add("tool", "approval sent: " + (approved ? "approved" : "denied"));
  }
  const approve = document.createElement("button");
  approve.textContent = "Approve";
  approve.addEventListener("click", () => decide(true));
  row.appendChild(approve);
  const deny = document.createElement("button");
  deny.textContent = "Deny";
  deny.addEventListener("click", () => decide(false));
  row.appendChild(deny);
  el.appendChild(row);
  logEl.scrollTop = logEl.scrollHeight;
}

function showMeter(line) {
  if (!line) return;
  meterText.textContent = line;
  const match = /Context:\\s*(\\d+)\\/(\\d+)/.exec(line);
  if (match && Number(match[2]) > 0) {
    fill.style.width = Math.min(100, (Number(match[1]) / Number(match[2])) * 100) + "%";
  }
}

function clamp01(value) {
  return Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;
}

function frameMouth(frame) {
  if (typeof frame.mouth_open === "number") {
    return clamp01(frame.mouth_open);
  }
  const shapes = frame.params || frame.blendShapes || {};
  if (frame.format === "vrm") {
    return clamp01(Number(shapes.aa || shapes.ih || shapes.ou || 0));
  }
  return clamp01(Number(shapes.ParamMouthOpenY || 0));
}

function drawAvatar(frame) {
  const width = avatarCanvas.width;
  const height = avatarCanvas.height;
  const shapes = frame.params || frame.blendShapes || {};
  const mouth = frameMouth(frame);
  const expression = frame.expression || "idle";
  const eyeOpen = frame.format === "vrm"
    ? 1 - Number(shapes.blink || 0)
    : Number(shapes.ParamEyeLOpen ?? 1);
  avatarCtx.clearRect(0, 0, width, height);
  avatarCtx.fillStyle = "#8882";
  avatarCtx.beginPath();
  avatarCtx.arc(width / 2, height / 2, height * 0.38, 0, Math.PI * 2);
  avatarCtx.fill();
  avatarCtx.fillStyle = "#2a7";
  const eyeY = height * 0.42;
  const eyeX = width * 0.12;
  for (const direction of [-1, 1]) {
    avatarCtx.beginPath();
    avatarCtx.ellipse(
      width / 2 + direction * eyeX, eyeY, 10, Math.max(2, 14 * eyeOpen),
      0, 0, Math.PI * 2
    );
    avatarCtx.fill();
  }
  avatarCtx.strokeStyle = "#e6b";
  avatarCtx.lineWidth = 6;
  avatarCtx.beginPath();
  avatarCtx.ellipse(
    width / 2, height * 0.68, 34, 4 + 30 * mouth, 0, 0, Math.PI * 2
  );
  avatarCtx.stroke();
  avatarCtx.fillStyle = "#888";
  avatarCtx.font = "12px system-ui, sans-serif";
  avatarCtx.fillText((frame.format || "") + " / " + expression, 8, 16);
}

function fillSelect(select, values, current) {
  select.textContent = "";
  for (const value of values) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    option.selected = value === current;
    select.appendChild(option);
  }
}

async function loadVoiceProviders() {
  let data;
  try {
    const response = await fetch("/api/voice/providers");
    if (!response.ok) return;
    data = await response.json();
  } catch (err) {
    return;
  }
  fillSelect(avatarFormat, ["live2d", "vrm"], data.avatar_format);
  fillSelect(llmProvider, data.available.llm || [], data.llm_provider);
  fillSelect(ttsProvider, data.available.tts || [], data.tts_provider);
}

function sendVoiceConfig() {
  if (ws.readyState !== WebSocket.OPEN) return;
  ws.send(JSON.stringify({
    type: "voice_config",
    avatar_format: avatarFormat.value,
    llm_provider: llmProvider.value,
    tts_provider: ttsProvider.value,
  }));
}

let recorder = null;
let captureToken = 0;

function downsample(samples, inputRate) {
  if (inputRate === 16000) return samples;
  const ratio = inputRate / 16000;
  const output = new Float32Array(Math.floor(samples.length / ratio));
  for (let i = 0; i < output.length; i++) {
    output[i] = samples[Math.floor(i * ratio)];
  }
  return output;
}

function encodePcm16(chunks) {
  let total = 0;
  for (const chunk of chunks) total += chunk.length;
  const buffer = new ArrayBuffer(total * 2);
  const view = new DataView(buffer);
  let offset = 0;
  for (const chunk of chunks) {
    for (let i = 0; i < chunk.length; i++) {
      const sample = Math.max(-1, Math.min(1, chunk[i]));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
      offset += 2;
    }
  }
  return new Uint8Array(buffer);
}

function base64FromBytes(bytes) {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

// uvicorn drops a WebSocket frame over 16 MiB, so a long utterance goes up in
// chunks that the server concatenates before STT.
const VOICE_CHUNK_BYTES = 512 * 1024;

function sendVoiceAudio(pcm) {
  for (let offset = 0; offset < pcm.length; offset += VOICE_CHUNK_BYTES) {
    if (ws.readyState !== WebSocket.OPEN) return;
    const end = Math.min(offset + VOICE_CHUNK_BYTES, pcm.length);
    ws.send(JSON.stringify({
      type: "voice_audio",
      audio_b64: base64FromBytes(pcm.subarray(offset, end)),
      sample_rate: 16000,
      end_of_speech: end === pcm.length,
    }));
  }
}

async function startRecording(token) {
  if (recorder) return;
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    if (token === captureToken) add("error", "microphone unavailable: " + err);
    return;
  }
  if (token !== captureToken) {
    stream.getTracks().forEach((track) => track.stop());
    return;
  }
  const context = new (window.AudioContext || window.webkitAudioContext)();
  const source = context.createMediaStreamSource(stream);
  const processor = context.createScriptProcessor(4096, 1, 1);
  const chunks = [];
  processor.onaudioprocess = (event) => {
    chunks.push(downsample(event.inputBuffer.getChannelData(0), context.sampleRate));
  };
  source.connect(processor);
  processor.connect(context.destination);
  recorder = { stream, context, source, processor, chunks };
  micButton.textContent = "Recording...";
}

async function stopRecording(sendAudio) {
  const active = recorder;
  if (!active) return;
  recorder = null;
  micButton.textContent = "Push to talk";
  active.processor.onaudioprocess = null;
  active.processor.disconnect();
  active.source.disconnect();
  for (const track of active.stream.getTracks()) track.stop();
  await active.context.close();
  if (!sendAudio || active.chunks.length === 0) return;
  const pcm = encodePcm16(active.chunks);
  if (pcm.length === 0 || ws.readyState !== WebSocket.OPEN) return;
  suppressPlayback = false;
  activeTurnSeq = Math.max(activeTurnSeq, minAllowedTurnSeq - 1);
  minAllowedTurnSeq = Math.max(minAllowedTurnSeq, activeTurnSeq + 1);
  sendVoiceAudio(pcm);
}

let playbackContext = null;

function applyAvatarFrame(frame) {
  if (!frame) return;
  if (frame.format) currentAvatarFormat = frame.format;
  const bridge = window.myAgentsAvatarBridge;
  if (typeof bridge.onFrame === "function") {
    try {
      bridge.onFrame(frame);
    } catch (err) {
      console.error(err);
    }
  }
  const renderer = bridge.renderers[frame.format];
  if (typeof renderer === "function") {
    try {
      renderer(frame);
    } catch (err) {
      console.error(err);
    }
  }
  drawAvatar(frame);
}

function isIdleFrame(frame) {
  return frame.speaking === false && frame.expression === "idle";
}

function isStaleTurn(frame) {
  const turnSeq = Number(frame.turn_seq || 0);
  return turnSeq !== 0 && (turnSeq < activeTurnSeq || turnSeq < minAllowedTurnSeq);
}

function queueAvatarFrame(frame) {
  if (isStaleTurn(frame)) return;
  const isControl = frame.expression === "thinking" && frame.speaking !== true;
  if (isControl) {
    const turnSeq = Number(frame.turn_seq || 0);
    if (turnSeq > activeTurnSeq) {
      activeTurnSeq = turnSeq;
    }
    queuedAvatarFrames = [];
    applyAvatarFrame(frame);
    return;
  }
  if (suppressPlayback && !isIdleFrame(frame)) return;
  if (!voiceSequenceActive) {
    applyAvatarFrame(frame);
    return;
  }
  if (!playbackStarted) {
    queuedAvatarFrames.push(frame);
    return;
  }
  scheduleAvatarFrame(frame);
}

function scheduleAvatarFrame(frame) {
  const elapsed = performance.now() - playbackStartMs;
  const delay = Math.max(0, Number(frame.timestamp_ms || 0) - elapsed);
  const timer = setTimeout(() => {
    pendingAvatarTimers = pendingAvatarTimers.filter((item) => item !== timer);
    if (isStaleTurn(frame)) return;
    if (suppressPlayback && !isIdleFrame(frame)) return;
    applyAvatarFrame(frame);
    if (isIdleFrame(frame)) voiceSequenceActive = false;
  }, delay);
  pendingAvatarTimers.push(timer);
}

function flushAvatarFrames() {
  if (suppressPlayback) {
    queuedAvatarFrames = [];
    return;
  }
  const frames = queuedAvatarFrames;
  queuedAvatarFrames = [];
  for (const frame of frames) {
    if (isStaleTurn(frame)) continue;
    scheduleAvatarFrame(frame);
  }
}

function stopVoicePlayback(suppress = true) {
  suppressPlayback = suppress;
  queuedAvatarFrames = [];
  playbackStarted = false;
  for (const timer of pendingAvatarTimers) clearTimeout(timer);
  pendingAvatarTimers = [];
  if (activeAudioSource) {
    try {
      activeAudioSource.onended = null;
      activeAudioSource.stop();
      activeAudioSource.disconnect();
    } catch (err) {
      // source may already have ended
    }
    activeAudioSource = null;
  }
  if (activeAudioElement) {
    try {
      activeAudioElement.pause();
      activeAudioElement.currentTime = 0;
      if (activeAudioElement.dataset.objectUrl) {
        URL.revokeObjectURL(activeAudioElement.dataset.objectUrl);
      }
    } catch (err) {
      // element may already have ended
    }
    activeAudioElement = null;
  }
  voiceSequenceActive = false;
  applyAvatarFrame({
    type: "avatar_frame",
    format: currentAvatarFormat,
    timestamp_ms: 0,
    mouth_open: 0,
    expression: "idle",
    speaking: false,
    params: { ParamMouthOpenY: 0 },
    blendShapes: { aa: 0, ih: 0, ou: 0 },
  });
}

async function playVoice(data) {
  if (suppressPlayback || isStaleTurn(data)) return;
  let bytes;
  try {
    bytes = Uint8Array.from(atob(data.audio_b64), (char) => char.charCodeAt(0));
  } catch (err) {
    return;
  }
  stopVoicePlayback(false);
  voiceSequenceActive = true;
  playbackStarted = false;
  if (data.audio_format !== "pcm16") {
    const mime = data.audio_format === "mp3" ? "audio/mpeg" : "audio/wav";
    const url = URL.createObjectURL(new Blob([bytes], { type: mime }));
    const audio = new Audio(url);
    audio.dataset.objectUrl = url;
    activeAudioElement = audio;
    const started = () => {
      if (activeAudioElement !== audio || suppressPlayback) return;
      playbackStarted = true;
      playbackStartMs = performance.now();
      flushAvatarFrames();
    };
    const failed = () => {
      if (activeAudioElement === audio) stopVoicePlayback();
    };
    audio.onended = () => {
      if (activeAudioElement === audio) activeAudioElement = null;
      URL.revokeObjectURL(url);
      voiceSequenceActive = false;
    };
    try {
      audio.play().then(started).catch(failed);
    } catch (err) {
      failed();
    }
    return;
  }
  const view = new DataView(bytes.buffer);
  const count = Math.floor(bytes.length / 2);
  if (!count) {
    voiceSequenceActive = false;
    stopVoicePlayback();
    return;
  }
  if (!playbackContext) {
    playbackContext = new (window.AudioContext || window.webkitAudioContext)();
  }
  const ctx = playbackContext;
  if (ctx.state === "suspended") {
    try {
      await ctx.resume();
    } catch (err) {
      // No audio means no lipsync: drop queued frames and show idle.
      stopVoicePlayback();
      return;
    }
  }
  if (suppressPlayback || isStaleTurn(data)) {
    stopVoicePlayback();
    return;
  }
  const buffer = ctx.createBuffer(
    1, count, Number(data.sample_rate) || 24000
  );
  const channel = buffer.getChannelData(0);
  for (let i = 0; i < count; i++) channel[i] = view.getInt16(i * 2, true) / 32768;
  const source = ctx.createBufferSource();
  source.buffer = buffer;
  source.connect(ctx.destination);
  activeAudioSource = source;
  source.onended = () => {
    if (activeAudioSource === source) activeAudioSource = null;
  };
  try {
    source.start();
  } catch (err) {
    // A failed start plays nothing, so the lipsync must not advance.
    stopVoicePlayback();
    return;
  }
  playbackStarted = true;
  playbackStartMs = performance.now();
  flushAvatarFrames();
}

const scheme = location.protocol === "https:" ? "wss:" : "ws:";
const ws = new WebSocket(scheme + "//" + location.host + "/ws");

ws.onmessage = (event) => {
  let data;
  try { data = JSON.parse(event.data); } catch (err) { return; }
  if (data.type === "avatar_frame") {
    queueAvatarFrame(data);
  } else if (data.type === "assistant_message") {
    add("assistant", data.text);
    showMeter(data.meter);
  } else if (data.type === "tool_event") {
    const status = data.timed_out ? "timed out" : "exit " + data.exit_code;
    add("tool", "$ " + data.command + "\\n" + status);
  } else if (data.type === "error") {
    add("error", data.code + ": " + data.message);
  } else if (data.type === "worker_completed") {
    add("tool", "worker " + data.task_id + " (" + data.kind + "/" + data.status +
      "): " + data.summary);
  } else if (data.type === "mcp_notification") {
    add("tool", "mcp " + data.source + "/" + data.event_name + ": " + data.summary);
  } else if (data.type === "approval_request") {
    addApproval(data);
  } else if (data.type === "approval_ack") {
    add("tool", "approval " + data.request_id + ": " +
      (data.approved ? "approved" : "denied") +
      " (resolved: " + data.resolved + ")");
  } else if (data.type === "voice_transcript") {
    add("user", data.text);
  } else if (data.type === "voice_audio_out") {
    playVoice(data).catch((err) => console.error(err));
  } else if (data.type === "voice_config_ack") {
    avatarFormat.value = data.avatar_format;
    currentAvatarFormat = data.avatar_format;
    add("tool", "voice: " + data.avatar_format + " / " +
      data.llm_provider + " / " + data.tts_provider);
  } else if (data.type === "voice_cancelled") {
    minAllowedTurnSeq = Math.max(
      minAllowedTurnSeq, (Number(data.turn_seq) || activeTurnSeq) + 1
    );
    add("tool", "voice cancelled");
  }
};

document.getElementById("form").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  if (ws.readyState !== WebSocket.OPEN) {
    add("error", "socket is not connected");
    return;
  }
  add("user", text);
  ws.send(JSON.stringify({ type: "user_message", text: text }));
  input.value = "";
});

function sendVoiceCancel() {
  if (ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "voice_cancel" }));
  }
}

function bargeIn() {
  captureToken += 1;
  stopVoicePlayback();
  sendVoiceCancel();
}

micButton.addEventListener("pointerdown", (event) => {
  event.preventDefault();
  bargeIn();
  const token = captureToken;
  startRecording(token);
});
for (const name of ["pointerup", "pointerleave", "pointercancel"]) {
  micButton.addEventListener(name, (event) => {
    event.preventDefault();
    captureToken += 1;
    stopRecording(true);
  });
}
stopButton.addEventListener("click", () => {
  captureToken += 1;
  stopRecording(false);
  stopVoicePlayback();
  sendVoiceCancel();
});
avatarFormat.addEventListener("change", sendVoiceConfig);
llmProvider.addEventListener("change", sendVoiceConfig);
ttsProvider.addEventListener("change", sendVoiceConfig);
loadVoiceProviders();
</script>
</body>
</html>
"""


class ConnectionManager:
    def __init__(self, send_timeout_sec: float = 5.0) -> None:
        self._connections: set[WebSocket] = set()
        self._send_timeout_sec = send_timeout_sec

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        self._connections.discard(websocket)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        # Send concurrently so one slow client cannot stall the session.
        snapshot = list(self._connections)
        results = await asyncio.gather(
            *(asyncio.wait_for(websocket.send_json(payload), timeout=self._send_timeout_sec) for websocket in snapshot),
            return_exceptions=True,
        )
        for websocket, result in zip(snapshot, results, strict=True):
            if not isinstance(result, BaseException):
                continue
            self.disconnect(websocket)
            with suppress(Exception):
                await asyncio.wait_for(websocket.close(code=1008), timeout=1.0)


@dataclass(frozen=True, slots=True)
class VoiceAudioCommand:
    pcm_bytes: bytes
    sample_rate: int
    end_of_speech: bool


@dataclass(frozen=True, slots=True)
class VoiceCancelCommand:
    pass


@dataclass(frozen=True, slots=True)
class VoiceConfigCommand:
    options: dict[str, str]


ClientMessage = UserMessageEvent | ApprovalResponseEvent | VoiceAudioCommand | VoiceCancelCommand | VoiceConfigCommand


def _parse_client_message(raw: str) -> ClientMessage:
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("message must be a JSON object")
    message_type = payload.get("type")
    if message_type == "user_message":
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        return UserMessageEvent(text=text)
    if message_type == "voice_audio":
        encoded = payload.get("audio_b64")
        if not isinstance(encoded, str) or not encoded:
            raise ValueError("audio_b64 must be a non-empty string")
        pcm_bytes = base64.b64decode(encoded)
        sample_rate = payload.get("sample_rate", 16000)
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
            raise ValueError("sample_rate must be an integer")
        end_of_speech = payload.get("end_of_speech", True)
        if not isinstance(end_of_speech, bool):
            raise ValueError("end_of_speech must be a boolean")
        return VoiceAudioCommand(pcm_bytes, sample_rate, end_of_speech)
    if message_type == "voice_cancel":
        return VoiceCancelCommand()
    if message_type == "voice_config":
        options: dict[str, str] = {}
        for key in ("avatar_format", *_VOICE_PROVIDER_KEYS):
            value = payload.get(key)
            if value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a non-empty string")
            options[key] = value
        return VoiceConfigCommand(options)
    if message_type == "approval_response":
        request_id = payload.get("request_id")
        approved = payload.get("approved")
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("request_id must be a non-empty string")
        if not isinstance(approved, bool):
            raise ValueError("approved must be a boolean")
        return ApprovalResponseEvent(request_id=request_id, approved=approved)
    raise ValueError(f"unsupported message type: {message_type!r}")


def _approval_payload(event: ApprovalRequestEvent) -> dict[str, Any]:
    return {
        "type": "approval_request",
        "request_id": event.request_id,
        "task_id": event.task_id,
        "action_summary": event.action_summary,
        "reason": event.reason,
    }


def _schedule_payload(job: Any) -> dict[str, Any]:
    next_run = getattr(job, "next_run_time", None)
    return {
        "job_id": job.id,
        "trigger": str(job.trigger),
        "next_run_time": next_run.isoformat() if next_run is not None else None,
        "builtin": is_builtin_job(job),
    }


def _is_int_in_range(value: Any, low: int, high: int) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


_DEFAULT_TRUSTED_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1", "testserver"})

# The harness keeps these schedule ids in its own transient job store, so user
# schedules may reuse the same ids without replacing or deleting them.
_CONSOLIDATION_SCHEDULE_ID = "daily_consolidation"
_HEARTBEAT_SCHEDULE_ID = "heartbeat"

_ORIGIN_SCHEME = {"ws": "http", "wss": "https"}


def _is_allowed_host_origin(headers: Mapping[str, str], scheme: str, allowed_hosts: set[str]) -> bool:
    """Reject DNS rebinding and cross-site hijacking before serving."""
    host_header = headers.get("host")
    if not host_header:
        return False
    try:
        hostname = urlsplit(f"http://{host_header}").hostname
    except ValueError:
        return False
    if hostname is None or hostname.lower() not in allowed_hosts:
        return False
    origin = headers.get("origin")
    if origin is None:
        return True  # non-browser clients do not send Origin
    try:
        parts = urlsplit(origin)
    except ValueError:
        return False
    expected_scheme = _ORIGIN_SCHEME.get(scheme, scheme)
    return parts.scheme == expected_scheme and parts.netloc.lower() == host_header.lower()


def _signature_matches(secret: str, raw_body: bytes, signature: str | None) -> bool:
    if not signature:
        return False
    provided = signature.strip()
    if provided.lower().startswith("sha256="):
        provided = provided[7:]
    expected = hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, provided.lower())


def _parse_run_at(raw: Any) -> datetime:
    if not isinstance(raw, str):
        raise ValueError("run_at must be an ISO 8601 string")
    return datetime.fromisoformat(raw.replace("Z", "+00:00"))


def _cancel_once(task: asyncio.Task[Any] | None) -> None:
    """Cancel at most once: a repeat lands inside the task's own cleanup."""
    if task is not None and not task.done() and not task.cancelling():
        task.cancel()


def _first_provider(names: list[str], kind: str) -> str:
    if not names:
        raise RuntimeError(f"voice registry has no {kind} providers")
    return names[0]


def _vault_snapshot(vault: Vault) -> str:
    lines: list[str] = []
    for rel_path in vault.list_notes():
        try:
            size = (vault.root / rel_path).stat().st_size
        except OSError:
            continue
        lines.append(f"{rel_path.as_posix()}\t{size}")
    return "\n".join(lines)


def _validate_no_overlap(workspace_path: Path, vault_path: Path) -> None:
    workspace = workspace_path.expanduser().resolve()
    vault = vault_path.expanduser().resolve()
    if workspace == vault or workspace.is_relative_to(vault) or vault.is_relative_to(workspace):
        raise ValueError("workspace_path and obsidian_vault_path must not overlap")


def create_app(
    settings: Settings | None = None,
    *,
    llm: LLMClient | None = None,
    bash_sandbox: BashSandbox | None = None,
    cua_runner: CuaRunner | None = None,
    bus: EventBus | None = None,
    history: HistoryStore | None = None,
    voice_registry: VoiceProviderRegistry | None = None,
    voice_pipeline: CascadeVoicePipeline | None = None,
    avatar_controller: AvatarController | None = None,
    heartbeat_check_fn: Callable[[], Any] | None = None,
    worker_llm: LLMClient | None = None,
    allowed_hosts: set[str] | None = None,
    enable_scheduler: bool = True,
    pwa_dist_dir: Path | None = None,
) -> FastAPI:
    app_settings = load_settings() if settings is None else settings
    _validate_no_overlap(app_settings.workspace_path, app_settings.obsidian_vault_path)
    trusted_hosts = {host.lower() for host in _DEFAULT_TRUSTED_HOSTS | (allowed_hosts or set())}

    event_bus = EventBus(app_settings.db_path) if bus is None else bus
    chat_llm = OpenAICompatibleLLMClient(app_settings, timeout_sec=app_settings.llm_timeout_sec) if llm is None else llm
    bash = create_bash_sandbox(app_settings) if bash_sandbox is None else bash_sandbox
    vault = Vault(app_settings.obsidian_vault_path)
    consolidation = DailyConsolidation(Vault(app_settings.obsidian_vault_path, VaultRole.CONSOLIDATION))
    store = HistoryStore(app_settings.workspace_path / "history.json") if history is None else history
    meter = ResourceMeter(
        app_settings.max_context_tokens,
        app_settings.input_cost_per_1m,
        app_settings.output_cost_per_1m,
    )
    ws_manager = ConnectionManager()

    if voice_registry is None:
        registry = VoiceProviderRegistry()
        registry.register_llm("default", ChatClientVoiceLLM(chat_llm, model=app_settings.llm_model))
        registry.register_tts("default", OpenAICompatibleTTS(app_settings))
        registry.register_stt("default", OpenAICompatibleSTT(app_settings))
        registry.register_vad("default", EnergyVAD.from_settings(app_settings))
    else:
        registry = voice_registry
    active_providers = {
        "llm": _first_provider(registry.list_llms(), "llm"),
        "tts": _first_provider(registry.list_tts(), "tts"),
        "stt": _first_provider(registry.list_stt(), "stt"),
        "vad": _first_provider(registry.list_vad(), "vad"),
    }
    pipeline = (
        voice_pipeline
        if voice_pipeline is not None
        else CascadeVoicePipeline(
            vad=registry.get_vad(active_providers["vad"]),
            stt=registry.get_stt(active_providers["stt"]),
            llm=registry.get_llm(active_providers["llm"]),
            tts=registry.get_tts(active_providers["tts"]),
        )
    )
    avatar = avatar_controller if avatar_controller is not None else AvatarController(app_settings.voice_avatar_format)

    async def broadcast_approval(event: ApprovalRequestEvent) -> None:
        # Push straight to the socket: the foreground may be busy in a turn.
        ag_ui_service.approval_requested(event)
        await ws_manager.broadcast(_approval_payload(event))

    gate = ApprovalGate(event_bus, on_request=broadcast_approval)
    cua = (
        cua_runner
        if cua_runner is not None
        else CuaRunner(
            gate=gate,
            auto_approve=app_settings.cua_skip_confirmation,
        )
    )
    workers = BackgroundWorkerManager(
        event_bus, app_settings, worker_llm or chat_llm, bash, cua_runner=cua, vault=vault
    )

    async def send_assistant(text: str) -> None:
        await ws_manager.broadcast({"type": "assistant_message", "text": text, "meter": meter.format()})

    async def send_error(code: str, message: str) -> None:
        await ws_manager.broadcast({"type": "error", "code": code, "message": message})

    session = ForegroundSession(
        app_settings,
        event_bus,
        chat_llm,
        bash,
        vault,
        store,
        worker_manager=workers,
        approval_gate=gate,
        meter=meter,
        on_response=send_assistant,
        on_error=send_error,
    )
    ag_ui_service = AgUIService(
        session,
        configured=llm is not None or bool(app_settings.llm_base_url.strip() and app_settings.llm_model.strip()),
    )
    workers.on_status = ag_ui_service.live.worker_status
    mcp_receiver = MCPEventsReceiver(event_bus)
    scheduler = AgentScheduler(event_bus, app_settings.db_path.with_name(f"{app_settings.db_path.stem}_scheduler.db"))
    monitor = HeartbeatMonitor(event_bus, heartbeat_check_fn or (lambda: _vault_snapshot(vault)))

    voice_tasks: set[asyncio.Task[None]] = set()
    voice_turn_seq = 0

    def voice_payload() -> dict[str, Any]:
        return {
            "avatar_format": avatar.avatar_format,
            "llm_provider": active_providers["llm"],
            "tts_provider": active_providers["tts"],
            "stt_provider": active_providers["stt"],
            "vad_provider": active_providers["vad"],
            "available": {
                "llm": registry.list_llms(),
                "tts": registry.list_tts(),
                "stt": registry.list_stt(),
                "vad": registry.list_vad(),
            },
        }

    def apply_voice_config(options: dict[str, str]) -> dict[str, Any]:
        if format_name := options.get("avatar_format"):
            avatar.set_format(format_name)
        if name := options.get("llm_provider"):
            pipeline.set_llm(registry.get_llm(name))
            active_providers["llm"] = name
        if name := options.get("tts_provider"):
            pipeline.set_tts(registry.get_tts(name))
            active_providers["tts"] = name
        if name := options.get("stt_provider"):
            pipeline.set_stt(registry.get_stt(name))
            active_providers["stt"] = name
        if name := options.get("vad_provider"):
            pipeline.set_vad(registry.get_vad(name))
            active_providers["vad"] = name
        return voice_payload()

    def cancel_voice_turn() -> None:
        nonlocal voice_turn_seq
        voice_turn_seq += 1
        for task in tuple(voice_tasks):
            _cancel_once(task)
        pipeline.cancel_current()
        # A voice barge-in also stops the text turn that is still running.
        session.interrupt_turn()

    async def send_avatar_state(expression: AvatarExpression, *, turn_seq: int = 0) -> None:
        payload = avatar.build_state_frame(expression).to_ws_payload()
        payload["turn_seq"] = turn_seq
        await ws_manager.broadcast(payload)

    def voice_history() -> list[dict[str, Any]]:
        """History for a voice turn; a broken pair is reported, never rewritten."""
        history = store.load()
        validate_chat_history(history)
        return history

    def record_voice_exchange(history: list[dict[str, Any]], turn: VoiceTurnResult) -> None:
        messages = [
            *history,
            {"role": "user", "content": turn.transcript},
            {"role": "assistant", "content": turn.reply_text},
        ]
        # Only a whole history reaches the file; save() mirrors the rule for the backup.
        validate_chat_history(messages)
        store.save(messages)

    async def run_voice_turn(
        pcm_bytes: bytes,
        sample_rate: int,
        *,
        seq: int,
        vad: VADProvider,
        tts_name: str,
    ) -> None:
        try:
            if not vad.is_speech(pcm_bytes, sample_rate):
                await send_avatar_state("idle", turn_seq=seq)
                await ws_manager.broadcast(
                    {"type": "error", "code": "voice_no_speech", "message": "no speech detected"}
                )
                return
            await send_avatar_state("thinking", turn_seq=seq)
            # History is shared with text turns, so both take the same lock. The
            # running text turn is cancelled first, and its Bash cleanup and tool
            # results settle before this turn reads a pair from the file.
            async with session.turn_lock:
                if seq != voice_turn_seq:
                    return
                history = voice_history()
                turn = await pipeline.process_utterance(pcm_bytes, sample_rate=sample_rate, history=history)
                if seq != voice_turn_seq:
                    return
                # Bash or a user may edit the file while the voice providers run.
                record_voice_exchange(voice_history(), turn)
            ag_ui_service.live.changed()
            if seq != voice_turn_seq:
                return
            await ws_manager.broadcast({"type": "voice_transcript", "text": turn.transcript})
            await ws_manager.broadcast(
                {
                    "type": "assistant_message",
                    "text": turn.reply_text,
                    "source": "voice",
                    "tts": tts_name,
                    "meter": meter.format(),
                }
            )
            await ws_manager.broadcast(
                {
                    "type": "voice_audio_out",
                    "audio_b64": base64.b64encode(turn.audio.audio_bytes).decode("ascii"),
                    "sample_rate": turn.audio.sample_rate,
                    "audio_format": turn.audio.audio_format,
                    "tts": tts_name,
                    "turn_seq": seq,
                }
            )
            for frame in avatar.build_lipsync_frames(
                turn.audio.audio_bytes,
                sample_rate=turn.audio.sample_rate,
                audio_format=turn.audio.audio_format,
                reply_text=turn.reply_text,
            ):
                if seq != voice_turn_seq:
                    return
                payload = frame.to_ws_payload()
                payload["turn_seq"] = seq
                await ws_manager.broadcast(payload)
        except asyncio.CancelledError:
            # A superseded turn must not overwrite the next turn's thinking frame.
            if seq == voice_turn_seq:
                with suppress(Exception):
                    await asyncio.shield(send_avatar_state("idle", turn_seq=seq))
            raise
        except HistoryError as exc:
            # A corrupt original stays byte-for-byte as the user left it.
            _LOG.warning("voice turn refused history: %s", exc)
            with suppress(Exception):
                await ws_manager.broadcast({"type": "error", "code": exc.code, "message": str(exc)})
                await send_avatar_state("idle", turn_seq=seq)
        except Exception as exc:
            _LOG.warning("voice turn failed: %s", exc)
            with suppress(Exception):
                await ws_manager.broadcast({"type": "error", "code": "voice_turn_failed", "message": str(exc)})
                await send_avatar_state("idle", turn_seq=seq)

    def start_voice_turn(pcm_bytes: bytes, sample_rate: int) -> None:
        nonlocal voice_turn_seq
        voice_turn_seq += 1
        seq = voice_turn_seq
        for task in tuple(voice_tasks):
            _cancel_once(task)
        pipeline.cancel_current()
        session.interrupt_turn()
        task = asyncio.create_task(
            run_voice_turn(
                pcm_bytes,
                sample_rate,
                seq=seq,
                vad=registry.get_vad(active_providers["vad"]),
                tts_name=active_providers["tts"],
            )
        )
        voice_tasks.add(task)

        def _clear(finished: asyncio.Task[None]) -> None:
            voice_tasks.discard(finished)
            if not finished.cancelled() and (failure := finished.exception()) is not None:
                _LOG.warning("voice turn crashed: %s", failure)

        task.add_done_callback(_clear)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
        ag_ui_service.live.closing = False
        vault.ensure_initialized(create_prompt_notes=True)
        await event_bus.start()
        if enable_scheduler:
            scheduler.add_cron_job(
                _CONSOLIDATION_SCHEDULE_ID,
                hour=getattr(app_settings, "consolidation_hour", 3),
                callback=consolidation.run,
                builtin=True,
            )
            scheduler.add_interval_job(
                _HEARTBEAT_SCHEDULE_ID,
                seconds=app_settings.heartbeat_interval_sec,
                callback=monitor.check_once,
                builtin=True,
            )
            scheduler.start()
        try:
            await workers.start()
            await session.start()
            yield
        finally:
            # Stop new work first, then release waiters, then drain, then the bus.
            if enable_scheduler:
                scheduler.stop()
            await ag_ui_service.close()
            await session.stop()
            await workers.stop()
            gate.cancel_all()
            cancel_voice_turn()
            while voice_tasks:
                await asyncio.gather(*list(voice_tasks), return_exceptions=True)
                await asyncio.sleep(0)
            await event_bus.close()

    app = FastAPI(lifespan=lifespan)
    app.state.settings = app_settings
    app.state.bus = event_bus
    app.state.scheduler = scheduler
    app.state.scheduler_enabled = enable_scheduler
    app.state.consolidation = consolidation
    app.state.workers = workers
    app.state.session = session
    app.state.approvals = gate
    app.state.cua_runner = cua
    app.state.mcp_receiver = mcp_receiver
    app.state.ws_manager = ws_manager
    app.state.voice_registry = registry
    app.state.voice_pipeline = pipeline
    app.state.avatar_controller = avatar
    app.state.active_voice_providers = active_providers
    app.state.history = store
    app.state.meter = meter
    app.state.ag_ui = ag_ui_service

    @app.middleware("http")
    async def guard_host_origin(request: Request, call_next: Callable[[Request], Any]) -> Any:
        if app_settings.dev_allow_insecure_host_origin:
            return await call_next(request)
        if not _is_allowed_host_origin(request.headers, request.url.scheme, trusted_hosts):
            return JSONResponse(
                {"code": "forbidden", "message": "host or origin is not allowed"},
                status_code=403,
            )
        return await call_next(request)

    if app_settings.dev_allow_insecure_host_origin:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["*"],
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/")
    async def index() -> HTMLResponse:
        return HTMLResponse(_INDEX_HTML)

    @app.post("/ag-ui")
    async def ag_ui_endpoint(request: Request) -> Response:
        return await ag_ui_service.handle_request(request)

    @app.get("/ag-ui/connect")
    async def ag_ui_connect() -> Response:
        return ag_ui_service.connect()

    @app.get("/ag-ui/threads/main/messages")
    async def ag_ui_thread_messages() -> Response:
        return ag_ui_service.messages()

    @app.get("/api/voice/providers")
    @app.get("/api/voice/config")
    async def get_voice_config() -> dict[str, Any]:
        return voice_payload()

    @app.post("/api/voice/config")
    async def update_voice_config(payload: dict[str, Any]) -> Any:
        options: dict[str, str] = {}
        for key in ("avatar_format", *_VOICE_PROVIDER_KEYS):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                options[key] = value
        try:
            return apply_voice_config(options)
        except KeyError as exc:
            return JSONResponse({"code": "unknown_provider", "message": str(exc)}, status_code=404)

    @app.get("/api/jobs")
    async def list_jobs(status: str | None = None) -> list[dict[str, Any]]:
        return [asdict(job) for job in await workers.list_jobs(status)]

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> Any:
        job = await workers.get_job(job_id)
        if job is None:
            return JSONResponse({"code": "job_not_found", "message": f"no job: {job_id}"}, status_code=404)
        return asdict(job)

    @app.post("/api/jobs", status_code=202)
    async def create_job(payload: dict[str, Any]) -> Any:
        kind = payload.get("kind")
        prompt = payload.get("prompt")
        timeout_sec = payload.get("timeout_sec")
        metadata = payload.get("metadata")
        if not isinstance(kind, str) or not isinstance(prompt, str) or not prompt.strip():
            return JSONResponse(
                {"code": "invalid_job", "message": "kind and prompt are required"},
                status_code=400,
            )
        if timeout_sec is not None and not (
            isinstance(timeout_sec, int) and not isinstance(timeout_sec, bool) and timeout_sec > 0
        ):
            return JSONResponse(
                {"code": "invalid_job", "message": "timeout_sec must be a positive integer"},
                status_code=400,
            )
        try:
            job = await workers.submit(
                kind,
                prompt,
                task_id=payload.get("task_id"),
                metadata=metadata if isinstance(metadata, dict) else None,
                timeout_sec=timeout_sec,
            )
        except ValueError as exc:
            return JSONResponse({"code": "invalid_job", "message": str(exc)}, status_code=400)
        return asdict(job)

    @app.get("/api/approvals")
    async def list_approvals() -> list[dict[str, Any]]:
        return [_approval_payload(event) for event in gate.pending_requests()]

    @app.post("/api/approvals")
    async def respond_approval(payload: dict[str, Any]) -> Any:
        request_id = payload.get("request_id")
        approved = payload.get("approved")
        if not isinstance(request_id, str) or not request_id.strip():
            return JSONResponse(
                {"code": "invalid_approval", "message": "request_id is required"},
                status_code=400,
            )
        if not isinstance(approved, bool):
            return JSONResponse(
                {"code": "invalid_approval", "message": "approved must be a boolean"},
                status_code=400,
            )
        await event_bus.publish(ApprovalResponseEvent(request_id=request_id, approved=approved))
        resolved = gate.resolve(request_id, approved)
        return {"request_id": request_id, "approved": approved, "resolved": resolved}

    @app.post("/api/consolidation/run")
    async def run_consolidation() -> Any:
        try:
            report = await consolidation.run()
        except (OSError, ValueError) as exc:
            return JSONResponse({"code": "consolidation_failed", "message": str(exc)}, status_code=500)
        return asdict(report)

    @app.get("/api/schedules")
    async def list_schedules() -> list[dict[str, Any]]:
        if not enable_scheduler:
            return []
        return [_schedule_payload(job) for job in scheduler.list_jobs()]

    @app.post("/api/schedules", status_code=201)
    async def create_schedule(payload: dict[str, Any]) -> Any:
        if not enable_scheduler:
            return JSONResponse(
                {"code": "scheduler_not_running", "message": "scheduler is disabled"},
                status_code=503,
            )
        job_id = payload.get("job_id")
        prompt = payload.get("prompt")
        if not isinstance(job_id, str) or not job_id.strip():
            return JSONResponse({"code": "invalid_schedule", "message": "job_id is required"}, status_code=400)
        if not isinstance(prompt, str) or not prompt.strip():
            return JSONResponse({"code": "invalid_schedule", "message": "prompt is required"}, status_code=400)
        # A built-in id is kept by the harness in another store, so the user job
        # can keep the requested id without replacing or deleting it.
        job_id = job_id.strip()
        try:
            if "run_at" in payload:
                run_at = _parse_run_at(payload["run_at"])
                created = scheduler.add_once_job(job_id, run_at, prompt)
            else:
                hour = payload.get("hour")
                minute = payload.get("minute", 0)
                if not _is_int_in_range(hour, 0, 23) or not _is_int_in_range(minute, 0, 59):
                    return JSONResponse(
                        {
                            "code": "invalid_schedule",
                            "message": "hour (0-23) and minute (0-59) are required",
                        },
                        status_code=400,
                    )
                created = scheduler.add_cron_job(job_id, hour=hour, minute=minute, prompt=prompt)
        except (TypeError, ValueError) as exc:
            return JSONResponse({"code": "invalid_schedule", "message": str(exc)}, status_code=400)
        return {"job_id": created}

    @app.delete("/api/schedules/{job_id}")
    async def delete_schedule(job_id: str) -> Any:
        if not enable_scheduler:
            return JSONResponse(
                {"code": "scheduler_not_running", "message": "scheduler is disabled"},
                status_code=503,
            )
        requested = job_id.strip()
        if requested not in {job.id for job in scheduler.list_jobs(builtin=False)}:
            return JSONResponse(
                {"code": "schedule_not_found", "message": f"no schedule: {job_id}"},
                status_code=404,
            )
        # Built-in jobs live in another store, so only the user copy is removed.
        scheduler.remove_job(requested)
        return {"job_id": job_id, "removed": True}

    @app.post("/api/mcp/webhook")
    @app.post("/mcp/events", include_in_schema=False)
    async def receive_mcp_webhook(request: Request) -> Any:
        raw_body = await request.body()
        # Signature verification is opt-in: only when a secret is configured.
        if app_settings.mcp_webhook_secret and not _signature_matches(
            app_settings.mcp_webhook_secret, raw_body, request.headers.get("x-mcp-signature")
        ):
            return JSONResponse(
                {"code": "invalid_signature", "message": "MCP webhook signature is missing or invalid"},
                status_code=401,
            )
        try:
            payload = json.loads(raw_body)
        except (TypeError, ValueError):
            return JSONResponse({"code": "invalid_json", "message": "body must be JSON"}, status_code=400)
        try:
            event = await mcp_receiver.receive_webhook(payload)
        except ValueError as exc:
            return JSONResponse({"code": "invalid_payload", "message": str(exc)}, status_code=400)
        return JSONResponse({"status": "accepted", "event_id": event.event_id}, status_code=202)

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        if not app_settings.dev_allow_insecure_host_origin and not _is_allowed_host_origin(
            websocket.headers, websocket.url.scheme, trusted_hosts
        ):
            await websocket.close(code=1008)
            return
        await ws_manager.connect(websocket)
        # A reloaded or restarted client must still see approvals already waiting.
        for event in gate.pending_requests():
            await websocket.send_json(_approval_payload(event))
        # Per-connection chunks: one client's half utterance must never reach another.
        voice_chunks = bytearray()
        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                text = message.get("text")
                if text is None:
                    continue
                try:
                    command = _parse_client_message(text)
                except ValueError as exc:
                    await websocket.send_json({"type": "error", "code": "invalid_payload", "message": str(exc)})
                    continue
                if isinstance(command, VoiceAudioCommand):
                    voice_chunks.extend(command.pcm_bytes)
                    if command.end_of_speech:
                        full_pcm = bytes(voice_chunks)
                        voice_chunks.clear()
                        start_voice_turn(full_pcm, command.sample_rate)
                    else:
                        await websocket.send_json({"type": "voice_chunk_ack", "buffered_bytes": len(voice_chunks)})
                    continue
                if isinstance(command, VoiceCancelCommand):
                    voice_chunks.clear()
                    cancel_voice_turn()
                    await ws_manager.broadcast(avatar.build_state_frame("idle").to_ws_payload())
                    await websocket.send_json({"type": "voice_cancelled", "turn_seq": voice_turn_seq})
                    continue
                if isinstance(command, VoiceConfigCommand):
                    try:
                        applied = apply_voice_config(command.options)
                    except KeyError as exc:
                        await websocket.send_json({"type": "error", "code": "unknown_provider", "message": str(exc)})
                        continue
                    await websocket.send_json({"type": "voice_config_ack", **applied})
                    await ws_manager.broadcast(avatar.build_state_frame("idle").to_ws_payload())
                    continue
                if isinstance(command, ApprovalResponseEvent):
                    await event_bus.publish(command)
                    # Resolve inline too: the foreground may be busy in a turn.
                    resolved = gate.resolve(command.request_id, command.approved)
                    await websocket.send_json(
                        {
                            "type": "approval_ack",
                            "request_id": command.request_id,
                            "approved": command.approved,
                            "resolved": resolved,
                        }
                    )
                    continue
                await event_bus.publish(command)
        except WebSocketDisconnect:
            pass
        finally:
            pipeline.reset_buffer()
            ws_manager.disconnect(websocket)

    resolved_pwa_dir = _DEFAULT_PWA_DIST if pwa_dist_dir is None else pwa_dist_dir
    if (resolved_pwa_dir / "index.html").is_file():

        @app.get("/pwa", include_in_schema=False)
        async def pwa_redirect() -> RedirectResponse:
            return RedirectResponse(url="/pwa/", status_code=307)

        app.mount("/pwa", StaticFiles(directory=str(resolved_pwa_dir), html=True), name="pwa")
    else:

        @app.get("/pwa", include_in_schema=False)
        @app.get("/pwa/", include_in_schema=False)
        async def pwa_not_built() -> JSONResponse:
            return JSONResponse(
                {
                    "code": "pwa_not_built",
                    "message": "Build the PWA first: cd pwa && npm install && npm run build",
                },
                status_code=503,
            )

    return app


def main() -> None:
    settings = load_settings()
    app = create_app(settings)

    class Server(uvicorn.Server):
        async def shutdown(self, sockets: list[socket] | None = None) -> None:
            # Uvicorn drains HTTP requests before lifespan teardown. End the
            # open subscriptions first, otherwise shutdown waits indefinitely.
            await app.state.ag_ui.close()
            await super().shutdown(sockets)

    Server(uvicorn.Config(app, host=settings.host, port=settings.port)).run()


if __name__ == "__main__":
    main()
