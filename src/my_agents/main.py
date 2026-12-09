"""FastAPI entry point: one WebSocket into the event bus and foreground session.

Run it with ``python -m my_agents.main`` or, without import side effects,
``uvicorn my_agents.main:create_app --factory``.
"""

import asyncio
import base64
import json
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

from my_agents.bus import (
    ApprovalRequestEvent,
    ApprovalResponseEvent,
    EventBus,
    UserMessageEvent,
)
from my_agents.config import AvatarFormat, Settings, load_settings
from my_agents.llm import LLMClient, OpenAICompatibleLLMClient
from my_agents.mcp import MCPEventsReceiver
from my_agents.memory import (
    DailyConsolidationBatch,
    VaultAdapter,
    VaultRole,
    init_vault,
)
from my_agents.result import AppError, Err, Ok, Result
from my_agents.sandbox import (
    ApprovalCoordinator,
    BashSandbox,
    CuaDriverWorker,
    SandboxMounts,
    create_bash_sandbox,
)
from my_agents.sessions import (
    BackgroundWorkerManager,
    CuaRunner,
    ForegroundSession,
    HeartbeatMonitor,
    SchedulerService,
)
from my_agents.voice import (
    AvatarController,
    AvatarExpression,
    CascadeVoicePipeline,
    ChatClientVoiceLLM,
    EnergyVAD,
    OpenAICompatibleSTT,
    OpenAICompatibleTTS,
    STTProvider,
    TTSProvider,
    VADProvider,
    VoiceLLMProvider,
    VoiceProviderRegistry,
)

_LOG = logging.getLogger(__name__)

_RESERVED_JOB_IDS = frozenset({"daily_consolidation", "heartbeat"})
_MAX_MCP_BODY_BYTES = 1_048_576
_MAX_VOICE_AUDIO_B64_CHARS = 6_000_000
_MAX_VOICE_AUDIO_BYTES = 4_194_304
_MIN_VOICE_SAMPLE_RATE = 8000
_MAX_VOICE_SAMPLE_RATE = 48000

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
  ws.send(JSON.stringify({
    type: "voice_audio",
    audio_b64: base64FromBytes(pcm),
    sample_rate: 16000,
    end_of_speech: true,
  }));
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
            *(
                asyncio.wait_for(
                    websocket.send_json(payload), timeout=self._send_timeout_sec
                )
                for websocket in snapshot
            ),
            return_exceptions=True,
        )
        for websocket, result in zip(snapshot, results, strict=True):
            if not isinstance(result, BaseException):
                continue
            self.disconnect(websocket)
            try:
                await asyncio.wait_for(websocket.close(code=1008), timeout=1.0)
            except Exception:  # the socket may already be gone
                pass


_DEFAULT_WS_HOSTS: frozenset[str] = frozenset(
    {"localhost", "127.0.0.1", "::1", "testserver"}
)

_ORIGIN_SCHEME = {"ws": "http", "wss": "https"}

_VOICE_PROVIDER_KEYS = {
    "llm_provider": "llm",
    "tts_provider": "tts",
    "stt_provider": "stt",
    "vad_provider": "vad",
}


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


async def _send_ws_error(websocket: WebSocket, error: AppError) -> None:
    await websocket.send_json(
        {"type": "error", "code": error.code, "message": error.message}
    )


def _first_provider(names: list[str]) -> str:
    if not names:
        raise RuntimeError("voice registry has no providers")
    return names[0]


def _require_provider[T](result: Result[T, AppError]) -> T:
    if isinstance(result, Err):
        raise RuntimeError(f"voice provider is not available: {result.error}")
    return result.value


class _SessionVoiceLLM:
    """Route the pipeline's LLM step through the single foreground session."""

    def __init__(
        self, session: ForegroundSession, custom_llm: VoiceLLMProvider | None
    ) -> None:
        self._session = session
        self._custom_llm = custom_llm

    async def generate(
        self, user_text: str, history: list[dict[str, Any]] | None = None
    ) -> Result[str, AppError]:
        return await self._session.run_voice_turn(
            user_text, custom_llm=self._custom_llm
        )


def _approval_payload(event: ApprovalRequestEvent) -> dict[str, Any]:
    return {
        "type": "approval_request",
        "request_id": event.request_id,
        "task_id": event.task_id,
        "action_summary": event.action_summary,
        "reason": event.reason,
    }


def _is_allowed_http_or_ws_request(
    headers: Mapping[str, str], scheme: str, allowed_hosts: set[str]
) -> bool:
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
    return (
        parts.scheme == expected_scheme and parts.netloc.lower() == host_header.lower()
    )


def _parse_client_message(
    raw: str,
) -> Result[
    UserMessageEvent
    | ApprovalResponseEvent
    | VoiceAudioCommand
    | VoiceCancelCommand
    | VoiceConfigCommand,
    AppError,
]:
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        return Err(AppError("invalid_payload", "message must be JSON", str(exc)))
    if not isinstance(payload, dict):
        return Err(AppError("invalid_payload", "message must be a JSON object"))
    message_type = payload.get("type")
    if message_type == "user_message":
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            return Err(AppError("empty_text", "text must be a non-empty string"))
        return Ok(UserMessageEvent(text=text))
    if message_type == "voice_audio":
        encoded = payload.get("audio_b64")
        if not isinstance(encoded, str) or not encoded:
            return Err(
                AppError("invalid_payload", "audio_b64 must be a non-empty string")
            )
        # Size check before decoding so oversized payloads never allocate PCM.
        if len(encoded) > _MAX_VOICE_AUDIO_B64_CHARS:
            return Err(
                AppError(
                    "invalid_payload",
                    f"audio_b64 exceeds {_MAX_VOICE_AUDIO_B64_CHARS} characters",
                )
            )
        try:
            pcm_bytes = base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            return Err(
                AppError("invalid_payload", "audio_b64 must be valid base64", str(exc))
            )
        if len(pcm_bytes) > _MAX_VOICE_AUDIO_BYTES:
            return Err(
                AppError(
                    "invalid_payload",
                    f"decoded audio exceeds {_MAX_VOICE_AUDIO_BYTES} bytes",
                )
            )
        sample_rate = payload.get("sample_rate", 16000)
        if (
            isinstance(sample_rate, bool)
            or not isinstance(sample_rate, int)
            or not _MIN_VOICE_SAMPLE_RATE <= sample_rate <= _MAX_VOICE_SAMPLE_RATE
        ):
            return Err(
                AppError(
                    "invalid_payload",
                    f"sample_rate must be an integer between "
                    f"{_MIN_VOICE_SAMPLE_RATE} and {_MAX_VOICE_SAMPLE_RATE}",
                )
            )
        end_of_speech = payload.get("end_of_speech", True)
        if not isinstance(end_of_speech, bool):
            return Err(AppError("invalid_payload", "end_of_speech must be a boolean"))
        return Ok(
            VoiceAudioCommand(
                pcm_bytes=pcm_bytes,
                sample_rate=sample_rate,
                end_of_speech=end_of_speech,
            )
        )
    if message_type == "voice_cancel":
        return Ok(VoiceCancelCommand())
    if message_type == "voice_config":
        options: dict[str, str] = {}
        for key in ("avatar_format", *_VOICE_PROVIDER_KEYS):
            if key not in payload:
                continue
            value = payload[key]
            if not isinstance(value, str) or not value.strip():
                return Err(
                    AppError("invalid_payload", f"{key} must be a non-empty string")
                )
            options[key] = value
        return Ok(VoiceConfigCommand(options=options))
    if message_type == "approval_response":
        request_id = payload.get("request_id")
        approved = payload.get("approved")
        if not isinstance(request_id, str) or not request_id.strip():
            return Err(
                AppError(
                    "invalid_approval_response",
                    "request_id must be a non-empty string",
                )
            )
        if not isinstance(approved, bool):
            return Err(
                AppError("invalid_approval_response", "approved must be a boolean")
            )
        return Ok(ApprovalResponseEvent(request_id=request_id, approved=approved))
    return Err(AppError("unknown_type", "unsupported message type"))


def _validate_no_overlap(workspace_path: Path, vault_path: Path) -> None:
    workspace = workspace_path.expanduser().resolve()
    vault = vault_path.expanduser().resolve()
    if (
        workspace == vault
        or workspace.is_relative_to(vault)
        or vault.is_relative_to(workspace)
    ):
        raise ValueError("workspace_path and obsidian_vault_path must not overlap")


def _vault_heartbeat_probe(
    vault_path: Path,
) -> Callable[[], Awaitable[Result[str, AppError]]]:
    async def probe() -> Result[str, AppError]:
        lines: list[str] = []
        for name in ("00_inbox", "01_handoffs"):
            directory = vault_path / name
            try:
                entries = sorted(directory.iterdir(), key=lambda path: path.name)
            except FileNotFoundError:
                lines.append(f"{name}: missing")
                continue
            except OSError as exc:
                return Err(
                    AppError(
                        "heartbeat_probe_failed",
                        f"cannot list {name}",
                        str(exc),
                    )
                )
            for entry in entries:
                if not entry.is_file():
                    continue
                try:
                    info = entry.stat()
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    return Err(
                        AppError(
                            "heartbeat_probe_failed",
                            f"cannot stat {entry.name}",
                            str(exc),
                        )
                    )
                lines.append(f"{name}/{entry.name}\t{info.st_size}\t{info.st_mtime_ns}")
        return Ok("\n".join(lines))

    return probe


def create_app(
    settings: Settings | None = None,
    *,
    llm_client: LLMClient | None = None,
    sandbox: BashSandbox | None = None,
    bus: EventBus | None = None,
    allowed_ws_hosts: set[str] | None = None,
    heartbeat_probe: Callable[[], Awaitable[Result[str, AppError]]] | None = None,
    light_llm_client: LLMClient | None = None,
    enable_scheduler: bool = True,
    worker_llm_client: LLMClient | None = None,
    cua_runner: CuaRunner | None = None,
    mcp_webhook_secret: str | None = None,
    voice_registry: VoiceProviderRegistry | None = None,
    voice_pipeline: CascadeVoicePipeline | None = None,
    avatar_controller: AvatarController | None = None,
) -> FastAPI:
    if settings is None:
        loaded = load_settings()
        if isinstance(loaded, Err):
            raise RuntimeError(f"invalid configuration: {loaded.error}")
        app_settings = loaded.value
    else:
        app_settings = settings

    _validate_no_overlap(app_settings.workspace_path, app_settings.obsidian_vault_path)
    probe = (
        heartbeat_probe
        if heartbeat_probe is not None
        else _vault_heartbeat_probe(app_settings.obsidian_vault_path)
    )

    event_bus = bus if bus is not None else EventBus(app_settings.db_path)
    ws_manager = ConnectionManager()
    trusted_ws_hosts = {
        host.lower() for host in _DEFAULT_WS_HOSTS | (allowed_ws_hosts or set())
    }
    llm = (
        llm_client
        if llm_client is not None
        else OpenAICompatibleLLMClient(app_settings)
    )
    light_llm = light_llm_client if light_llm_client is not None else llm
    if voice_registry is None:
        registry = VoiceProviderRegistry()
        default_session_llm = ChatClientVoiceLLM(llm, model=app_settings.llm_model)
        registry.register_llm("default", default_session_llm)
        if app_settings.effective_light_model != app_settings.llm_model:
            registry.register_llm(
                "light",
                ChatClientVoiceLLM(light_llm, model=app_settings.effective_light_model),
            )
        registry.register_tts("default", OpenAICompatibleTTS(app_settings))
        registry.register_stt("default", OpenAICompatibleSTT(app_settings))
        registry.register_vad("default", EnergyVAD())
        active_voice_providers = {
            "llm": "default",
            "tts": "default",
            "stt": "default",
            "vad": "default",
        }
    else:
        # An injected registry owns every provider, including one named "default".
        default_session_llm = None
        registry = voice_registry
        active_voice_providers = {
            "llm": _first_provider(registry.list_llms()),
            "tts": _first_provider(registry.list_tts()),
            "stt": _first_provider(registry.list_stt()),
            "vad": _first_provider(registry.list_vad()),
        }
    pipeline = (
        voice_pipeline
        if voice_pipeline is not None
        else CascadeVoicePipeline(
            vad=_require_provider(registry.get_vad(active_voice_providers["vad"])),
            stt=_require_provider(registry.get_stt(active_voice_providers["stt"])),
            llm=_require_provider(registry.get_llm(active_voice_providers["llm"])),
            tts=_require_provider(registry.get_tts(active_voice_providers["tts"])),
        )
    )
    avatar = (
        avatar_controller
        if avatar_controller is not None
        else AvatarController(avatar_format=app_settings.voice_avatar_format)
    )
    voice_tasks: set[asyncio.Task[None]] = set()
    voice_turn_seq = 0
    bash = sandbox if sandbox is not None else create_bash_sandbox(app_settings)
    consolidation_vault = VaultAdapter(
        app_settings.obsidian_vault_path, VaultRole.CONSOLIDATION
    )
    consolidation_pending_path = app_settings.db_path.with_name(
        f"{app_settings.db_path.stem}_consolidation_pending.json"
    )
    consolidation_batch = DailyConsolidationBatch(
        consolidation_vault,
        light_llm,
        light_model=app_settings.effective_light_model,
        pending_state_path=consolidation_pending_path,
    )
    scheduler_db = app_settings.db_path.with_name(
        f"{app_settings.db_path.stem}_scheduler.db"
    )
    scheduler_key = str(app_settings.db_path.resolve())
    scheduler = SchedulerService(scheduler_db, event_bus, service_key=scheduler_key)

    def cancel_voice_turn() -> None:
        nonlocal voice_turn_seq
        voice_turn_seq += 1
        for task in tuple(voice_tasks):
            task.cancel()
        pipeline.cancel_current()

    async def run_voice_turn(
        pcm_bytes: bytes,
        sample_rate: int,
        *,
        my_seq: int,
        vad: VADProvider,
        stt: STTProvider,
        bridge: VoiceLLMProvider,
        llm_name: str,
        tts: TTSProvider,
        tts_name: str,
        avatar_format: AvatarFormat,
    ) -> None:
        turn_avatar = AvatarController(avatar_format=avatar_format)

        async def send_state(expression: AvatarExpression) -> None:
            payload = turn_avatar.build_state_frame(expression).to_ws_payload()
            payload["turn_seq"] = my_seq
            await ws_manager.broadcast(payload)

        try:
            if my_seq != voice_turn_seq:
                return
            if not vad.is_speech(pcm_bytes, sample_rate=sample_rate):
                await send_state("idle")
                if my_seq != voice_turn_seq:
                    return
                await ws_manager.broadcast(
                    {
                        "type": "error",
                        "code": "voice_no_speech",
                        "message": "no speech detected",
                    }
                )
                return
            await send_state("thinking")
            result = await pipeline.process_utterance(
                pcm_bytes, sample_rate=sample_rate, stt=stt, llm=bridge, tts=tts
            )
            if my_seq != voice_turn_seq:
                return
            if isinstance(result, Err):
                if my_seq != voice_turn_seq:
                    return
                await send_state("idle")
                if my_seq != voice_turn_seq:
                    return
                await ws_manager.broadcast(
                    {
                        "type": "error",
                        "code": result.error.code,
                        "message": result.error.message,
                    }
                )
                return
            turn = result.value
            if my_seq != voice_turn_seq:
                return
            await ws_manager.broadcast(
                {"type": "voice_transcript", "text": turn.transcript}
            )
            if my_seq != voice_turn_seq:
                return
            await ws_manager.broadcast(
                {
                    "type": "assistant_message",
                    "text": turn.reply_text,
                    "source": "voice",
                    "llm": llm_name,
                    "tts": tts_name,
                }
            )
            if my_seq != voice_turn_seq:
                return
            await ws_manager.broadcast(
                {
                    "type": "voice_audio_out",
                    "audio_b64": base64.b64encode(turn.audio.audio_bytes).decode(
                        "ascii"
                    ),
                    "sample_rate": turn.audio.sample_rate,
                    "audio_format": turn.audio.audio_format,
                    "tts": tts_name,
                    "turn_seq": my_seq,
                }
            )
            for frame in turn_avatar.build_lipsync_frames(
                turn.audio.audio_bytes,
                sample_rate=turn.audio.sample_rate,
                audio_format=turn.audio.audio_format,
                reply_text=turn.reply_text,
            ):
                if my_seq != voice_turn_seq:
                    return
                payload = frame.to_ws_payload()
                payload["turn_seq"] = my_seq
                await ws_manager.broadcast(payload)
        except asyncio.CancelledError:
            # A superseded turn must not overwrite the next turn's thinking frame.
            if my_seq == voice_turn_seq:
                with suppress(Exception):
                    await asyncio.shield(send_state("idle"))
            raise

    def start_voice_turn(pcm_bytes: bytes, sample_rate: int) -> None:
        nonlocal voice_turn_seq
        voice_turn_seq += 1
        my_seq = voice_turn_seq
        for task in tuple(voice_tasks):
            task.cancel()
        pipeline.cancel_current()

        # Snapshot before the first await so a mid-turn config swap cannot leak.
        snap_stt_name = active_voice_providers["stt"]
        snap_llm_name = active_voice_providers["llm"]
        snap_tts_name = active_voice_providers["tts"]
        snap_vad_name = active_voice_providers["vad"]
        snap_avatar_format = avatar.avatar_format
        snap_stt = _require_provider(registry.get_stt(snap_stt_name))
        snap_llm = _require_provider(registry.get_llm(snap_llm_name))
        snap_tts = _require_provider(registry.get_tts(snap_tts_name))
        snap_vad = _require_provider(registry.get_vad(snap_vad_name))
        # Only the ChatClientVoiceLLM this app created routes through the session.
        custom_llm = (
            None
            if default_session_llm is not None and snap_llm is default_session_llm
            else snap_llm
        )
        bridge = _SessionVoiceLLM(app.state.session, custom_llm)

        task = asyncio.create_task(
            run_voice_turn(
                pcm_bytes,
                sample_rate,
                my_seq=my_seq,
                vad=snap_vad,
                stt=snap_stt,
                bridge=bridge,
                llm_name=snap_llm_name,
                tts=snap_tts,
                tts_name=snap_tts_name,
                avatar_format=snap_avatar_format,
            )
        )
        voice_tasks.add(task)

        def _clear(finished: asyncio.Task[None]) -> None:
            voice_tasks.discard(finished)
            if finished.cancelled():
                return
            failure = finished.exception()
            if failure is not None:
                _LOG.warning("voice turn failed: %s", failure)

        task.add_done_callback(_clear)

    async def apply_voice_config(websocket: WebSocket, options: dict[str, str]) -> None:
        avatar_format = options.get("avatar_format")
        if avatar_format is not None and avatar_format not in ("live2d", "vrm"):
            await _send_ws_error(
                websocket,
                AppError(
                    "invalid_avatar_format",
                    "avatar_format must be live2d or vrm",
                ),
            )
            return
        resolved_llm: VoiceLLMProvider | None = None
        resolved_tts: TTSProvider | None = None
        resolved_stt: STTProvider | None = None
        resolved_vad: VADProvider | None = None
        if "llm_provider" in options:
            found_llm = registry.get_llm(options["llm_provider"])
            if isinstance(found_llm, Err):
                await _send_ws_error(websocket, found_llm.error)
                return
            resolved_llm = found_llm.value
        if "tts_provider" in options:
            found_tts = registry.get_tts(options["tts_provider"])
            if isinstance(found_tts, Err):
                await _send_ws_error(websocket, found_tts.error)
                return
            resolved_tts = found_tts.value
        if "stt_provider" in options:
            found_stt = registry.get_stt(options["stt_provider"])
            if isinstance(found_stt, Err):
                await _send_ws_error(websocket, found_stt.error)
                return
            resolved_stt = found_stt.value
        if "vad_provider" in options:
            found_vad = registry.get_vad(options["vad_provider"])
            if isinstance(found_vad, Err):
                await _send_ws_error(websocket, found_vad.error)
                return
            resolved_vad = found_vad.value
        # Everything requested is valid now, so the swap below cannot be partial.
        if avatar_format is not None:
            applied_avatar = avatar.set_format(avatar_format)
            if isinstance(applied_avatar, Err):
                await _send_ws_error(websocket, applied_avatar.error)
                return
        if resolved_llm is not None:
            pipeline.set_llm(resolved_llm)
            active_voice_providers["llm"] = options["llm_provider"]
        if resolved_tts is not None:
            pipeline.set_tts(resolved_tts)
            active_voice_providers["tts"] = options["tts_provider"]
        if resolved_stt is not None:
            pipeline.set_stt(resolved_stt)
            active_voice_providers["stt"] = options["stt_provider"]
        if resolved_vad is not None:
            pipeline.set_vad(resolved_vad)
            active_voice_providers["vad"] = options["vad_provider"]
        await websocket.send_json(
            {
                "type": "voice_config_ack",
                "avatar_format": avatar.avatar_format,
                "llm_provider": active_voice_providers["llm"],
                "tts_provider": active_voice_providers["tts"],
                "stt_provider": active_voice_providers["stt"],
                "vad_provider": active_voice_providers["vad"],
                "available": {
                    "llm": registry.list_llms(),
                    "tts": registry.list_tts(),
                    "stt": registry.list_stt(),
                    "vad": registry.list_vad(),
                },
            }
        )
        await ws_manager.broadcast(avatar.build_state_frame("idle").to_ws_payload())

    async def _broadcast_approval(event: ApprovalRequestEvent) -> None:
        # Push straight to the socket: the foreground may be busy in a turn.
        await ws_manager.broadcast(_approval_payload(event))

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
        initialized = init_vault(app_settings.obsidian_vault_path)
        if isinstance(initialized, Err):
            raise RuntimeError(f"vault failed to initialize: {initialized.error}")
        started = await event_bus.start()
        if isinstance(started, Err):
            raise RuntimeError(f"event bus failed to start: {started.error}")
        approvals: ApprovalCoordinator | None = None
        workers: BackgroundWorkerManager | None = None
        session: ForegroundSession | None = None
        try:
            # Only finish an interrupted commit; never consolidate new inbox notes
            # before the daily time.
            try:
                consolidation_recovered = await consolidation_batch.commit_pending()
            except Exception as exc:
                _LOG.warning("pending consolidation recovery failed: %s", exc)
            else:
                if isinstance(consolidation_recovered, Err):
                    _LOG.warning(
                        "pending consolidation recovery failed: %s",
                        consolidation_recovered.error,
                    )
            session_vault = VaultAdapter(
                app_settings.obsidian_vault_path, VaultRole.SESSION
            )
            approvals = ApprovalCoordinator(event_bus, on_request=_broadcast_approval)
            cua_worker = CuaDriverWorker(
                SandboxMounts(
                    app_settings.workspace_path, app_settings.obsidian_vault_path
                ),
                event_bus,
                approvals,
                cua_image=app_settings.cua_docker_image,
                max_timeout_sec=app_settings.max_bash_timeout_sec,
                runtime=(
                    "apple_container"
                    if app_settings.sandbox_mode == "apple_container"
                    else "docker"
                ),
            )
            effective_cua = cua_runner if cua_runner is not None else cua_worker
            workers = BackgroundWorkerManager(
                app_settings,
                event_bus,
                worker_llm_client or llm,
                bash,
                session_vault,
                cua_runner=effective_cua,
            )
            mcp_receiver = MCPEventsReceiver(
                event_bus,
                webhook_secret=(
                    app_settings.mcp_webhook_secret
                    if mcp_webhook_secret is None
                    else mcp_webhook_secret
                ),
            )
            session = ForegroundSession(
                app_settings,
                event_bus,
                llm,
                bash,
                ws_manager.broadcast,
                vault=session_vault,
                workers=workers,
                approvals=approvals,
            )
            application.state.session = session
            application.state.approvals = approvals
            application.state.cua_worker = cua_worker
            application.state.workers = workers
            application.state.mcp_receiver = mcp_receiver
            recovered = await workers.recover_on_startup(
                app_settings.workspace_path / ".dispatch"
            )
            if isinstance(recovered, Err):
                _LOG.warning("worker recovery failed: %s", recovered.error)
            if enable_scheduler:

                async def run_consolidation() -> None:
                    result = await consolidation_batch.run()
                    if isinstance(result, Err):
                        _LOG.warning("daily consolidation failed: %s", result.error)

                scheduler.register_callback("daily_consolidation", run_consolidation)
                monitor = HeartbeatMonitor(
                    event_bus,
                    probe,
                    llm_client=light_llm,
                    light_model=app_settings.effective_light_model,
                )

                async def run_heartbeat() -> None:
                    result = await monitor.check()
                    if isinstance(result, Err):
                        _LOG.warning("heartbeat check failed: %s", result.error)

                scheduler.register_callback("heartbeat", run_heartbeat)
                scheduler_started = scheduler.start()
                if isinstance(scheduler_started, Err):
                    raise RuntimeError(
                        f"scheduler failed to start: {scheduler_started.error}"
                    )
                daily = scheduler.schedule_cron_callback(
                    "daily_consolidation",
                    hour=app_settings.consolidation_hour,
                    minute=0,
                    callback_key="daily_consolidation",
                )
                if isinstance(daily, Err):
                    raise RuntimeError(f"scheduler setup failed: {daily.error}")
                interval = scheduler.schedule_interval(
                    "heartbeat",
                    seconds=app_settings.heartbeat_interval_sec,
                    callback_key="heartbeat",
                )
                if isinstance(interval, Err):
                    raise RuntimeError(f"scheduler setup failed: {interval.error}")
            await session.start()
            yield
        finally:
            # Stop new work first, then release waiters, then drain, then the bus.
            if enable_scheduler:
                scheduler.stop()
            if workers is not None:
                workers.stop_accepting()
            if approvals is not None:
                approvals.cancel_all()
            if session is not None:
                await session.stop()
            if workers is not None:
                await workers.stop()
            cancel_voice_turn()
            while voice_tasks:
                await asyncio.gather(*list(voice_tasks), return_exceptions=True)
                await asyncio.sleep(0)
            await event_bus.close()

    app = FastAPI(lifespan=lifespan)
    app.state.settings = app_settings
    app.state.bus = event_bus
    app.state.ws_manager = ws_manager
    app.state.consolidation_batch = consolidation_batch
    app.state.scheduler = scheduler
    app.state.voice_registry = registry
    app.state.voice_pipeline = pipeline
    app.state.avatar_controller = avatar
    app.state.active_voice_providers = active_voice_providers
    app.state.voice_tasks = voice_tasks

    @app.middleware("http")
    async def guard(
        request: Request, call_next: Callable[[Request], Awaitable[Any]]
    ) -> Any:
        if not _is_allowed_http_or_ws_request(
            request.headers, request.url.scheme, trusted_ws_hosts
        ):
            return JSONResponse(
                {"code": "forbidden", "message": "host or origin is not allowed"},
                status_code=403,
            )
        return await call_next(request)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/voice/providers")
    async def voice_providers() -> Any:
        return {
            "avatar_format": avatar.avatar_format,
            "llm_provider": active_voice_providers["llm"],
            "tts_provider": active_voice_providers["tts"],
            "stt_provider": active_voice_providers["stt"],
            "vad_provider": active_voice_providers["vad"],
            "available": {
                "llm": registry.list_llms(),
                "tts": registry.list_tts(),
                "stt": registry.list_stt(),
                "vad": registry.list_vad(),
            },
        }

    @app.get("/")
    async def index() -> HTMLResponse:
        return HTMLResponse(_INDEX_HTML)

    @app.post("/mcp/events")
    async def receive_mcp_event(request: Request) -> Any:
        declared = request.headers.get("content-length")
        if declared is not None:
            try:
                too_large = int(declared) > _MAX_MCP_BODY_BYTES
            except ValueError:
                too_large = False
            if too_large:
                return JSONResponse(
                    {"code": "payload_too_large", "message": "body exceeds 1 MiB"},
                    status_code=413,
                )
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > _MAX_MCP_BODY_BYTES:
                return JSONResponse(
                    {"code": "payload_too_large", "message": "body exceeds 1 MiB"},
                    status_code=413,
                )
            chunks.append(chunk)
        raw_body = b"".join(chunks)
        try:
            payload = json.loads(raw_body)
        except (TypeError, ValueError):
            return JSONResponse(
                {"code": "invalid_json", "message": "body must be JSON"},
                status_code=400,
            )
        received = await app.state.mcp_receiver.receive_webhook(
            payload,
            raw_body=raw_body,
            signature=request.headers.get("x-mcp-signature"),
        )
        if isinstance(received, Err):
            return JSONResponse(
                {
                    "code": received.error.code,
                    "message": received.error.message,
                },
                status_code=(
                    401 if received.error.code == "invalid_signature" else 400
                ),
            )
        return JSONResponse(
            {"status": "accepted", "event_id": received.value.event_id},
            status_code=202,
        )

    @app.get("/api/jobs")
    async def list_jobs() -> Any:
        jobs = await event_bus.list_jobs()
        if isinstance(jobs, Err):
            return JSONResponse(
                {"code": jobs.error.code, "message": jobs.error.message},
                status_code=503,
            )
        return [asdict(job) for job in jobs.value]

    @app.post("/api/consolidation/run")
    async def run_consolidation_endpoint() -> Any:
        result = await consolidation_batch.run()
        if isinstance(result, Err):
            status = (
                400
                if result.error.code
                in {"permission_denied", "invalid_note", "invalid_path"}
                else 500
            )
            return JSONResponse(
                {"code": result.error.code, "message": result.error.message},
                status_code=status,
            )
        return asdict(result.value)

    @app.get("/api/schedules")
    async def list_schedules() -> Any:
        jobs = scheduler.list_jobs()
        if isinstance(jobs, Err):
            return JSONResponse(
                {"code": jobs.error.code, "message": jobs.error.message},
                status_code=503,
            )
        return [asdict(job) for job in jobs.value]

    @app.post("/api/schedules")
    async def create_schedule(payload: dict[str, Any]) -> Any:
        job_id = payload.get("job_id")
        prompt = payload.get("prompt")
        if not isinstance(job_id, str) or not job_id.strip():
            return JSONResponse(
                {"code": "invalid_schedule", "message": "job_id is required"},
                status_code=400,
            )
        job_id = job_id.strip()
        if job_id in _RESERVED_JOB_IDS:
            return JSONResponse(
                {
                    "code": "job_already_exists",
                    "message": f"job id is reserved: {job_id}",
                },
                status_code=409,
            )
        if not isinstance(prompt, str) or not prompt.strip():
            return JSONResponse(
                {"code": "invalid_schedule", "message": "prompt is required"},
                status_code=400,
            )
        if "run_at" in payload:
            raw_run_at = payload["run_at"]
            if not isinstance(raw_run_at, str):
                return JSONResponse(
                    {"code": "invalid_schedule", "message": "run_at must be ISO 8601"},
                    status_code=400,
                )
            try:
                run_at = datetime.fromisoformat(raw_run_at.replace("Z", "+00:00"))
            except ValueError:
                return JSONResponse(
                    {"code": "invalid_schedule", "message": "run_at must be ISO 8601"},
                    status_code=400,
                )
            scheduled = scheduler.schedule_once(
                job_id, run_at, prompt, replace_existing=False
            )
        else:
            hour = payload.get("hour")
            minute = payload.get("minute", 0)
            if (
                isinstance(hour, bool)
                or not isinstance(hour, int)
                or not 0 <= hour <= 23
                or isinstance(minute, bool)
                or not isinstance(minute, int)
                or not 0 <= minute <= 59
            ):
                return JSONResponse(
                    {
                        "code": "invalid_schedule",
                        "message": "hour (0-23) and minute (0-59) are required",
                    },
                    status_code=400,
                )
            scheduled = scheduler.schedule_cron(
                job_id,
                hour=hour,
                minute=minute,
                prompt=prompt,
                replace_existing=False,
            )
        if isinstance(scheduled, Err):
            status = (
                409
                if scheduled.error.code == "job_already_exists"
                else 503
                if scheduled.error.code == "scheduler_not_running"
                else 400
            )
            return JSONResponse(
                {"code": scheduled.error.code, "message": scheduled.error.message},
                status_code=status,
            )
        return {"job_id": scheduled.value}

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        if not _is_allowed_http_or_ws_request(
            websocket.headers, websocket.url.scheme, trusted_ws_hosts
        ):
            await websocket.close(code=1008)
            return
        await ws_manager.connect(websocket)
        # Per-connection chunks: one client's half utterance must never reach another.
        voice_chunks = bytearray()
        voice_sample_rate: int | None = None
        # A reloaded or restarted client must still see approvals already waiting.
        approvals = app.state.approvals
        if approvals is not None:
            for event in approvals.pending_requests():
                await websocket.send_json(_approval_payload(event))
        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "code": "unsupported_frame",
                            "message": "binary WebSocket frames are not supported",
                        }
                    )
                    continue
                text = message.get("text")
                if text is None:
                    continue
                parsed = _parse_client_message(text)
                if isinstance(parsed, Err):
                    await websocket.send_json(
                        {
                            "type": "error",
                            "code": parsed.error.code,
                            "message": parsed.error.message,
                        }
                    )
                    continue
                command = parsed.value
                if isinstance(command, VoiceAudioCommand):
                    if not command.end_of_speech:
                        if (
                            voice_sample_rate is not None
                            and voice_sample_rate != command.sample_rate
                        ):
                            await _send_ws_error(
                                websocket,
                                AppError(
                                    "invalid_payload",
                                    "sample_rate must stay consistent across chunks",
                                ),
                            )
                            continue
                        if (
                            len(voice_chunks) + len(command.pcm_bytes)
                            > _MAX_VOICE_AUDIO_BYTES
                        ):
                            voice_chunks.clear()
                            voice_sample_rate = None
                            await _send_ws_error(
                                websocket,
                                AppError(
                                    "invalid_payload",
                                    f"buffered audio exceeds "
                                    f"{_MAX_VOICE_AUDIO_BYTES} bytes",
                                ),
                            )
                            continue
                        voice_sample_rate = command.sample_rate
                        voice_chunks.extend(command.pcm_bytes)
                        await websocket.send_json(
                            {
                                "type": "voice_chunk_ack",
                                "buffered": True,
                                "buffered_bytes": len(voice_chunks),
                            }
                        )
                        continue
                    if (
                        voice_sample_rate is not None
                        and voice_sample_rate != command.sample_rate
                    ):
                        voice_chunks.clear()
                        voice_sample_rate = None
                        await _send_ws_error(
                            websocket,
                            AppError(
                                "invalid_payload",
                                "sample_rate must stay consistent across chunks",
                            ),
                        )
                        continue
                    full_pcm = bytes(voice_chunks) + command.pcm_bytes
                    voice_chunks.clear()
                    voice_sample_rate = None
                    if len(full_pcm) > _MAX_VOICE_AUDIO_BYTES:
                        await _send_ws_error(
                            websocket,
                            AppError(
                                "invalid_payload",
                                f"decoded audio exceeds {_MAX_VOICE_AUDIO_BYTES} bytes",
                            ),
                        )
                        continue
                    start_voice_turn(full_pcm, command.sample_rate)
                    continue
                if isinstance(command, VoiceCancelCommand):
                    voice_chunks.clear()
                    voice_sample_rate = None
                    cancel_voice_turn()
                    pipeline.reset_buffer()
                    await ws_manager.broadcast(
                        avatar.build_state_frame("idle").to_ws_payload()
                    )
                    await websocket.send_json(
                        {"type": "voice_cancelled", "turn_seq": voice_turn_seq}
                    )
                    continue
                if isinstance(command, VoiceConfigCommand):
                    await apply_voice_config(websocket, command.options)
                    continue
                if isinstance(command, ApprovalResponseEvent):
                    published = await event_bus.publish(command)
                    if isinstance(published, Err):
                        await websocket.send_json(
                            {
                                "type": "error",
                                "code": published.error.code,
                                "message": published.error.message,
                            }
                        )
                    # Resolve inline too: the foreground may be busy in a turn.
                    resolved = app.state.approvals.resolve(command)
                    await websocket.send_json(
                        {
                            "type": "approval_ack",
                            "request_id": command.request_id,
                            "approved": command.approved,
                            "resolved": resolved,
                        }
                    )
                    continue
                published = await event_bus.publish(command)
                if isinstance(published, Err):
                    await websocket.send_json(
                        {
                            "type": "error",
                            "code": published.error.code,
                            "message": published.error.message,
                        }
                    )
        except WebSocketDisconnect:
            pass
        finally:
            voice_chunks.clear()
            voice_sample_rate = None
            pipeline.reset_buffer()
            ws_manager.disconnect(websocket)

    return app


def main() -> None:
    uvicorn.run(create_app(), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
