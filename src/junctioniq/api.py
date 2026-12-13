"""The JunctionIQ web service: run simulations and serve the dashboard.

Start it with ``junctioniq serve``. Endpoints, all under ``/api``:

- ``GET /api/health``: version and whether the DQN model was found.
- ``GET /api/scenario``: the network geometry and the controllers on offer.
- ``GET /api/results``: the published evaluation from ``results/results.csv``.
- ``GET /api/replay?policy=dqn&seed=1000&scale=1.0``: simulate one day and return its replay.
  Replays are cached, and every simulation runs in a separate process, so several can run
  at once and a slow one never blocks the server.
- ``GET /api/simulate?policy=...``: the same day's headline metrics only.

When the built dashboard (``web/dist``) is present, it is served at ``/``.
"""

from __future__ import annotations

import asyncio
import os
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from multiprocessing import get_context
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from junctioniq import __version__
from junctioniq.control import CONTROL_MODE
from junctioniq.evaluate import PolicySpec, run_day
from junctioniq.replay import _dumps, geometry, published_results, record_day

POLICIES = ["fixed", "fixed:20", "actuated", "max-pressure", "random", "dqn"]

Seed = Annotated[int, Query(ge=0, le=1_000_000, description="which simulated day")]
Scale = Annotated[float, Query(ge=0.3, le=2.0, description="demand multiplier")]
Every = Annotated[int, Query(ge=1, le=10, description="seconds between replay frames")]


def _home() -> Path:
    """Folder holding models/, results/ and web/dist (the repository root by default)."""
    return Path(os.environ.get("JUNCTIONIQ_HOME", Path.cwd())).resolve()


class _Jobs:
    """Simulations in worker processes, with a small cache of finished results."""

    def __init__(self, workers: int, cache_size: int = 24) -> None:
        self.pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
        self.cache: OrderedDict[tuple, bytes | dict] = OrderedDict()
        self.cache_size = cache_size
        self.running: dict[tuple, asyncio.Future] = {}

    async def get(self, key: tuple, fn, *args):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if key not in self.running:  # identical requests share one simulation
            loop = asyncio.get_running_loop()
            self.running[key] = asyncio.ensure_future(loop.run_in_executor(self.pool, fn, *args))
        try:
            result = await self.running[key]
        finally:
            self.running.pop(key, None)
        self.cache[key] = result
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return result

    def close(self) -> None:
        self.pool.shutdown(cancel_futures=True)


def _replay_bytes(policy, seed, scale, model, every) -> bytes:
    return _dumps(record_day(policy, seed, scale, model, every=every)).encode()


def _metrics(policy, seed, scale, model) -> dict:
    metrics, _ = run_day(PolicySpec.parse(policy), seed, scale, model)
    return metrics


def create_app(
    home: Path | None = None,
    model: Path | None = None,
    workers: int | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    home = Path(home or _home())
    model = Path(model or home / "models" / "dqn-kowdenahalli.pt")
    static_dir = Path(static_dir or home / "web" / "dist")
    jobs = _Jobs(workers or max(1, min(4, (os.cpu_count() or 2))))
    geo = _dumps(geometry()).encode()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        jobs.close()

    app = FastAPI(
        title="JunctionIQ",
        version=__version__,
        summary="Learning traffic signal control for city junctions",
        lifespan=lifespan,
    )
    app.add_middleware(GZipMiddleware, minimum_size=2048)

    def check(policy: str) -> PolicySpec:
        try:
            spec = PolicySpec.parse(policy)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if spec.name == "dqn" and not model.is_file():
            raise HTTPException(503, f"The DQN model is missing ({model.name})")
        return spec

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "dqn_model": model.is_file()}

    @app.get("/api/scenario")
    def scenario() -> Response:
        return Response(geo, media_type="application/json")

    @app.get("/api/policies")
    def policies() -> list[dict]:
        return [
            {"id": p, "label": PolicySpec.parse(p).label, "runs_in": CONTROL_MODE[p.split(":")[0]]}
            for p in POLICIES
            if p != "dqn" or model.is_file()
        ]

    @app.get("/api/results")
    def results() -> list[dict]:
        path = home / "results" / "results.csv"
        if not path.is_file():
            raise HTTPException(404, "No published results")
        return published_results(path)

    @app.get("/api/replay")
    async def replay(policy: str, seed: Seed = 1000, scale: Scale = 1.0, every: Every = 1):
        spec = check(policy)
        args = (policy, seed, round(scale, 2), model if spec.name == "dqn" else None, every)
        body = await jobs.get(("replay", *args), _replay_bytes, *args)
        return Response(body, media_type="application/json")

    @app.get("/api/simulate")
    async def simulate(policy: str, seed: Seed = 1000, scale: Scale = 1.0) -> JSONResponse:
        spec = check(policy)
        args = (policy, seed, round(scale, 2), model if spec.name == "dqn" else None)
        metrics = await jobs.get(("metrics", *args), _metrics, *args)
        return JSONResponse({"policy": policy, "label": spec.label, "seed": seed, **metrics})

    if (static_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="dashboard")
    return app
