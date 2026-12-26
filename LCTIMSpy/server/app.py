"""FastAPI application factory."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .. import __version__
from ..core.errors import CacheError, DatasetError, LCTIMSError, SdkUnavailableError
from ..core.io.cache import Cache
from ..core.project.store import ProjectService
from .events import EventBus
from .jobs import Job, JobManager
from .registry import DatasetRegistry
from .security import SecurityMiddleware
from .settings import ServerSettings

STATIC_DIR = Path(__file__).parent / "static"


@dataclass
class AppState:
    settings: ServerSettings
    cache: Cache
    registry: DatasetRegistry
    bus: EventBus
    jobs: JobManager
    projects: ProjectService


def get_state(request: Request) -> AppState:
    return request.app.state.lctims


def create_app(settings: ServerSettings | None = None) -> FastAPI:
    settings = settings or ServerSettings()
    cache = Cache(settings.cache_dir)
    registry = DatasetRegistry(settings.state_dir, cache)
    bus = EventBus()

    def entry_for(dataset_id: str):
        ds = registry.get(dataset_id)
        return registry.cache_entry(ds) if ds is not None else None

    projects = ProjectService(settings.state_dir, entry_for, cache, on_change=bus.publish)

    def on_finished(job: Job) -> None:
        if job.kind == "integrate":
            from .routers.quant import finish_integrate_job

            finish_integrate_job(projects, bus, job)
            return
        if job.kind == "sites":
            from .routers.isoforms import finish_sites_job

            finish_sites_job(projects, bus, job)
            return
        if job.kind == "isoforms":
            return
        if job.kind in ("discover", "discover-cid"):
            bus.publish("discovery_run", {"job_id": job.id, "state": job.state,
                                          "dataset_id": job.dataset_id,
                                          "run_id": (job.result or {}).get("run_id")})
            return
        ds = registry.get(job.dataset_id) if job.dataset_id else None
        if ds is None:
            return
        if job.kind == "copy-local" and job.state == "done":
            ds = registry.update(ds.id, local_path=job.result["path"])
        bus.publish("dataset", registry.describe(ds))

    jobs = JobManager(bus, settings.max_concurrent_jobs, on_finished, settings.cancel_grace_s,
                      control_dir=settings.state_dir / "jobs")
    state = AppState(settings, cache, registry, bus, jobs, projects)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cache.sweep_partials()
        yield
        jobs.shutdown()
        projects.flush_autosave()

    app = FastAPI(title="LCTIMSpy", version=__version__, lifespan=lifespan,
                  docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.lctims = state
    app.add_middleware(SecurityMiddleware, token=settings.token,
                       allowed_hosts=settings.allowed_hosts, build_id=_build_id())

    @app.exception_handler(LCTIMSError)
    async def lctims_error(request: Request, exc: LCTIMSError):
        status = {SdkUnavailableError: 503, DatasetError: 422, CacheError: 409}.get(type(exc), 500)
        return JSONResponse(status_code=status, content={
            "error": type(exc).__name__, "detail": str(exc),
            "remediation": getattr(exc, "remediation", None)})

    from ..core.project.store import NoProject, RevisionConflict

    @app.exception_handler(RevisionConflict)
    async def revision_conflict(request: Request, exc: RevisionConflict):
        return JSONResponse(status_code=409, content={
            "error": "RevisionConflict", "detail": str(exc), "live_rev": exc.live})

    @app.exception_handler(NoProject)
    async def no_project(request: Request, exc: NoProject):
        return JSONResponse(status_code=409, content={"error": "NoProject", "detail": str(exc)})

    @app.exception_handler(ValueError)
    async def value_error(request: Request, exc: ValueError):
        return JSONResponse(status_code=422, content={"error": "ValueError", "detail": str(exc)})

    from .routers import analysis, datasets, discovery, isoforms, msms, project, quant, system
    from .routers import jobs as jobs_router

    for router in (system.router, datasets.router, jobs_router.router, analysis.router,
                   discovery.router, project.router, quant.router, msms.router, isoforms.router):
        app.include_router(router, prefix="/api")

    if (STATIC_DIR / "index.html").is_file():
        from fastapi.staticfiles import StaticFiles

        class Frontend(StaticFiles):
            """Hashed assets are immutable; index.html must be revalidated, or an
            upgraded app keeps loading the previous build's bundle from cache."""

            async def get_response(self, path, scope):
                response = await super().get_response(path, scope)
                if path.replace("\\", "/").startswith("assets/"):
                    response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
                else:
                    response.headers["Cache-Control"] = "no-cache"
                return response

        app.mount("/", Frontend(directory=STATIC_DIR, html=True), name="static")
    else:
        @app.get("/", include_in_schema=False)
        async def no_frontend():
            return JSONResponse({"message": "LCTIMSpy API is running; the web UI is not built yet.",
                                 "docs": "/api/docs"})

    return app


def _build_id() -> str | None:
    """Short id of the built UI (from index.html's size and mtime), or None if not built."""
    index = STATIC_DIR / "index.html"
    if not index.is_file():
        return None
    st = index.stat()
    return format(hash((st.st_size, st.st_mtime_ns)) & 0xFFFFFFFF, "08x")


def not_found(what: str, ident: str) -> HTTPException:
    return HTTPException(404, detail=f"{what} {ident!r} not found")
