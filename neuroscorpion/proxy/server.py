"""OpenAI-compatible SSE reverse proxy + live neural telemetry & intervention bridge."""

from __future__ import annotations

import asyncio
import json
import math
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from neuroscorpion.core.region_mapper import RegionMapper
from neuroscorpion.core.telemetry_bus import TelemetryBus, TelemetryFrame
from pathlib import Path
from neuroscorpion.proxy.control_bridge import ShmControlWriter
from neuroscorpion.proxy.steering_bridge import ShmSteeringWriter
from neuroscorpion.proxy.llamacpp_hook import ShmTelemetryReader, SystemMetricsSampler


def _compute_entropy_and_prob(logprobs_obj: dict[str, Any] | None) -> tuple[float, float]:
    """Compute Shannon entropy (bits) and top-1 probability from OpenAI logprobs payload."""
    if not logprobs_obj:
        return 0.0, 1.0
    content = logprobs_obj.get("content")
    if not content or not isinstance(content, list):
        return 0.0, 1.0
    first = content[0]
    top_lps = first.get("top_logprobs") or []
    if not top_lps:
        lp = first.get("logprob")
        if lp is None:
            return 0.0, 1.0
        p = min(max(math.exp(float(lp)), 1e-9), 1.0)
        return round(-p * math.log2(p), 4), round(p, 4)

    probs = [math.exp(float(item["logprob"])) for item in top_lps if "logprob" in item]
    total = sum(probs)
    if total <= 0:
        return 0.0, 1.0
    norm = [p / total for p in probs]
    entropy = -sum(p * math.log2(max(p, 1e-12)) for p in norm)
    return round(entropy, 4), round(max(norm), 4)


def _synthesize_region_energies(
    mapper: RegionMapper,
    entropy: float,
    top_prob: float,
    token_text: str,
    total_layers: int = 32,
) -> dict[str, dict[str, Any]]:
    """Estimate R1-R4 activity from token entropy when C++ /dev/shm tap is not attached."""
    norm_ent = min(entropy / 3.0, 1.0)
    is_code_or_symbol = any(c in token_text for c in "{}[]()=:;+-*/<>")
    layer_energies: dict[int, float] = {}
    for layer in range(total_layers):
        depth = layer / max(total_layers, 1)
        if depth < 0.15:
            val = 0.55 + 0.35 * (1.0 - top_prob)
        elif depth < 0.45:
            val = 0.45 + 0.45 * norm_ent
        elif depth < 0.80:
            val = 0.40 + (0.50 if is_code_or_symbol else 0.30) * norm_ent + 0.15 * (1.0 - top_prob)
        else:
            val = 0.60 + 0.30 * top_prob
        layer_energies[layer] = min(max(val, 0.05), 1.0)
    return mapper.aggregate_layer_energies(layer_energies, total_layers=total_layers)


def create_proxy_app(
    upstream_url: str = "http://127.0.0.1:8080",
    inject_logprobs: bool = True,
    total_layers: int = 36,
) -> FastAPI:
    bus = TelemetryBus(maxlen=4096)
    mapper = RegionMapper()
    shm_reader = ShmTelemetryReader()
    ctrl_writer = ShmControlWriter(total_layers=total_layers)
    steer_writer = ShmSteeringWriter()
    sys_metrics = SystemMetricsSampler(interval_sec=1.0)
    upstream = upstream_url.rstrip("/")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.client = httpx.AsyncClient(
            base_url=upstream,
            timeout=httpx.Timeout(connect=10.0, read=None, write=60.0, pool=10.0),
        )
        yield
        await app.state.client.aclose()
        shm_reader.close()
        ctrl_writer.close()
        steer_writer.close()

    app = FastAPI(title="NeuroScorpion Proxy", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.bus = bus
    app.state.mapper = mapper
    app.state.shm_reader = shm_reader
    app.state.ctrl_writer = ctrl_writer
    app.state.steer_writer = steer_writer

    def _build_regions(entropy: float, top_prob: float, token_text: str) -> tuple[str, dict[str, Any]]:
        samples = shm_reader.poll_samples()
        if samples:
            layer_energies = {s.layer_idx: s.l2_energy for s in samples}
            experts_by_layer = {s.layer_idx: s.expert_ids for s in samples if s.expert_ids}
            regions = mapper.aggregate_layer_energies(
                layer_energies,
                total_layers=shm_reader.total_layers,
                active_experts_by_layer=experts_by_layer,
            )
            return "shm", regions
        return "logprob_synth", _synthesize_region_energies(
            mapper, entropy=entropy, top_prob=top_prob, token_text=token_text, total_layers=total_layers
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        vram_u, vram_t, ram_u = sys_metrics.sample()
        return {
            "status": "ok",
            "upstream": upstream,
            "shm_tap_active": shm_reader.active,
            "interventions_armed": ctrl_writer.state.enabled,
            "steps_recorded": bus.step,
            "vram_used_mb": vram_u,
            "vram_total_mb": vram_t,
            "ram_used_mb": ram_u,
        }

    @app.get("/control/interventions")
    async def get_interventions() -> dict[str, Any]:
        return ctrl_writer.state.to_dict()

    @app.post("/control/interventions")
    async def set_interventions(request: Request) -> dict[str, Any]:
        payload = await request.json()
        return ctrl_writer.update(payload)

    @app.post("/control/reset")
    async def reset_interventions() -> dict[str, Any]:
        steer_writer.set_state(enabled=False)
        return ctrl_writer.reset()

    @app.get("/control/steering")
    async def get_steering() -> dict[str, Any]:
        return steer_writer.status()

    @app.post("/control/steering")
    async def set_steering(request: Request) -> dict[str, Any]:
        payload = await request.json()
        if payload.get("profile_path"):
            return steer_writer.load_npz(
                Path(payload["profile_path"]),
                alpha=float(payload.get("alpha", 1.0)),
                enable=bool(payload.get("enabled", True)),
            )
        return steer_writer.set_state(
            enabled=payload.get("enabled"),
            alpha=payload.get("alpha"),
        )

    @app.get("/telemetry/snapshot")
    async def telemetry_snapshot(limit: int = 64) -> dict[str, Any]:
        vram_u, vram_t, ram_u = sys_metrics.sample()
        return {
            "shm_tap_active": shm_reader.active,
            "vram_used_mb": vram_u,
            "vram_total_mb": vram_t,
            "ram_used_mb": ram_u,
            "frames": bus.recent(limit=limit),
        }

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        q = bus.subscribe()
        try:
            for frame in bus.recent(limit=32):
                await ws.send_json(frame)
            while True:
                try:
                    payload = await asyncio.wait_for(q.get(), timeout=1.5)
                    await ws.send_json(payload)
                except asyncio.TimeoutError:
                    vram_u, vram_t, ram_u = sys_metrics.sample()
                    last = bus.latest()
                    last_regions = (
                        last["regions"]
                        if last and last.get("regions")
                        else mapper.aggregate_layer_energies({}, total_layers=total_layers)
                    )
                    hb = bus.heartbeat_frame(
                        model="idle",
                        regions=last_regions,
                        vram_used_mb=vram_u,
                        vram_total_mb=vram_t,
                        ram_used_mb=ram_u,
                    )
                    await ws.send_json(hb.to_dict())
        except WebSocketDisconnect:
            pass
        finally:
            bus.unsubscribe(q)

    @app.get("/v1/models")
    async def list_models() -> JSONResponse:
        resp = await app.state.client.get("/v1/models")
        return JSONResponse(status_code=resp.status_code, content=resp.json())

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        body = await request.json()
        if inject_logprobs and "logprobs" not in body:
            body["logprobs"] = True
            body.setdefault("top_logprobs", 5)

        is_stream = bool(body.get("stream", False))
        model_name = str(body.get("model", "local-gguf"))

        if not is_stream:
            t0 = time.perf_counter()
            resp = await app.state.client.post("/v1/chat/completions", json=body)
            data = resp.json()
            elapsed = max(time.perf_counter() - t0, 1e-3)
            choices = data.get("choices") or []
            if choices:
                choice = choices[0]
                text = (choice.get("message") or {}).get("content", "")
                entropy, top_prob = _compute_entropy_and_prob(choice.get("logprobs"))
                source, regions = _build_regions(entropy, top_prob, text)
                vram_u, vram_t, ram_u = sys_metrics.sample()
                bus.publish(
                    TelemetryFrame(
                        step=bus.next_step(),
                        timestamp=time.time(),
                        model=data.get("model", model_name),
                        token=text[-32:],
                        token_id=0,
                        entropy=entropy,
                        top_prob=top_prob,
                        tokens_per_sec=round(max(len(text.split()), 1) / elapsed, 2),
                        source=source,
                        regions=regions,
                        vram_used_mb=vram_u,
                        vram_total_mb=vram_t,
                        ram_used_mb=ram_u,
                    )
                )
            return JSONResponse(status_code=resp.status_code, content=data)

        async def sse_generator() -> AsyncIterator[bytes]:
            t_start = time.perf_counter()
            token_count = 0
            async with app.state.client.stream("POST", "/v1/chat/completions", json=body) as resp:
                async for line in resp.aiter_lines():
                    if not line:
                        yield b"\n"
                        continue
                    yield (line + "\n").encode("utf-8")
                    if not line.startswith("data: "):
                        continue
                    raw = line[6:].strip()
                    if raw == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    tok = delta.get("content") or delta.get("reasoning_content") or ""
                    if not tok:
                        continue
                    token_count += 1
                    tps = round(token_count / max(time.perf_counter() - t_start, 1e-3), 2)
                    entropy, top_prob = _compute_entropy_and_prob(choice.get("logprobs"))
                    source, regions = _build_regions(entropy, top_prob, tok)
                    vram_u, vram_t, ram_u = sys_metrics.sample()
                    bus.publish(
                        TelemetryFrame(
                            step=bus.next_step(),
                            timestamp=time.time(),
                            model=chunk.get("model", model_name),
                            token=tok,
                            token_id=token_count,
                            entropy=entropy,
                            top_prob=top_prob,
                            tokens_per_sec=tps,
                            source=source,
                            regions=regions,
                            vram_used_mb=vram_u,
                            vram_total_mb=vram_t,
                            ram_used_mb=ram_u,
                        )
                    )

        return StreamingResponse(sse_generator(), media_type="text/event-stream")

    return app
