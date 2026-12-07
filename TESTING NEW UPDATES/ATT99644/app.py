"""FastAPI routes and short-lived session orchestration.

SAFE TO EDIT: user-facing messages and explicitly documented routes.
INTERNAL—usually don't edit: session transitions, server-side match decisions, and callbacks.
"""
from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import logging
from logging.handlers import RotatingFileHandler
import re
from threading import RLock
from time import perf_counter

import httpx
import cv2
import numpy as np
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

import config
from anti_spoof import AntiSpoofDetector, AntiSpoofSample, AntiSpoofSummary
from database import Database, DatabaseEmployeeNotFound, RegistrationDenied
from face_engine import FaceEngine, FaceError
from liveness import BlinkDetector, BlinkObservation
from security import new_token, require_admin_key, require_company_key, validate_callback_url

LOG_DIR = config.ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)
handler = RotatingFileHandler(LOG_DIR / "service.log", maxBytes=2_000_000, backupCount=3)
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL.upper(), logging.INFO), handlers=[handler, logging.StreamHandler()], format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("face-service")
recent_errors: deque[dict] = deque(maxlen=50)

db = Database()
face_engine = FaceEngine()
blink_detector = BlinkDetector()
anti_spoof_detector = AntiSpoofDetector(config.ANTI_SPOOF_MODEL_PATH, config.ANTI_SPOOF_THRESHOLD, config.ANTI_SPOOF_MIN_PASS_RATIO)
templates = Jinja2Templates(directory=str(config.ROOT / "templates"))
sessions: dict[str, dict] = {}
session_lock = RLock()  # Protects request threads from changing one session simultaneously.
verification_tasks: set[asyncio.Task] = set()
embedding_fetch_tasks: dict[str, asyncio.Task] = {}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def clean_expired() -> None:
    """Mark expired sessions while retaining their result for polling."""
    now = utcnow()
    with session_lock:
        for session in sessions.values():
            if session["status"] in {"PENDING", "WAITING_FOR_BLINK", "BLINK_DETECTED"} and session["expires_at"] <= now:
                session["status"] = "EXPIRED"


def get_session(token: str, kind: str | None = None) -> dict:
    clean_expired()
    with session_lock:
        session = sessions.get(token)
        if not session or (kind and session["kind"] != kind):
            raise HTTPException(404, "Session not found")
        if session["status"] == "EXPIRED":
            raise HTTPException(410, "Session expired")
        return session


async def send_callback(snapshot: dict) -> None:
    """Post only a terminal result—never images, scores, or embeddings."""
    if not snapshot.get("callback_url"):
        return
    payload = {"login_id": snapshot["login_id"], "session_id": snapshot["id"], "result": snapshot["status"].lower(), "matched": snapshot["status"] == "SUCCESS"}
    try:
        async with httpx.AsyncClient(timeout=config.CALLBACK_TIMEOUT, follow_redirects=False) as client:
            response = await client.post(snapshot["callback_url"], json=payload)
            response.raise_for_status()
    except Exception as exc:
        logger.error("callback_failed session=%s error=%s", snapshot["id"], type(exc).__name__)
        recent_errors.appendleft({"time": utcnow().isoformat(), "session_id": snapshot["id"], "category": "CALLBACK_FAILED"})


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.initialize()
    face_engine.load()  # Expensive model initialization happens exactly once.
    if config.REQUIRE_ANTI_SPOOF:
        try:
            anti_spoof_detector.load()
        except Exception:
            logger.exception("anti_spoof_initialization_failed")
    if config.REQUIRE_LIVENESS and config.BLINK_ENABLED:
        try:
            blink_detector.load()  # Project-local Face Landmarker task is loaded once.
        except Exception:
            logger.exception("liveness_initialization_failed")
    logger.info("service_started model=%s", config.MODEL_NAME)
    yield
    blink_detector.close()


app = FastAPI(title="Company Face Verification", lifespan=lifespan, root_path=config.URL_PREFIX)
app.mount("/static", StaticFiles(directory=str(config.ROOT / "static")), name="static")


class SessionRequest(BaseModel):
    login_id: str = Field(min_length=1, max_length=128)
    company_code: str = Field(min_length=1, max_length=128)
    #added by harshit 06 nov for new variable to input from user to save in database
    FaceCreatedBy: str = Field(min_length=1, max_length=128)
    callback_url: str | None = Field(default=None, max_length=2048)


def validated_request(body: SessionRequest) -> tuple[str, str, str | None]:
    login_id = body.login_id.strip()
    company_code = body.company_code.strip()
    #added by harshit 06 nov for new variable to input from user to save in database
    face_created_by = body.FaceCreatedBy.strip()

    if not re.fullmatch(r"[A-Za-z0-9_.@-]{1,128}", login_id):
        raise HTTPException(422, "login_id contains unsupported characters")

    if not re.fullmatch(r"[A-Za-z0-9_.@-]{1,128}", company_code):
        raise HTTPException(422, "company_code contains unsupported characters")

    try:
        callback = validate_callback_url(body.callback_url)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    return login_id, company_code, face_created_by, callback


def create_session(
    kind: str,
    login_id: str,
    company_code: str,
    #added by harshit 06 nov for new variable to input from user to save in database
    face_created_by: str,
    callback_url: str | None,
    stored=None
) -> dict:
    token = new_token()
    session = {
        "id": token, "kind": kind, "login_id": login_id, "callback_url": callback_url,
        "company_code": company_code, "FaceCreatedBy": face_created_by,
        #added by harshit 06 nov for new variable to input from user to save in database
        "created_at": utcnow(), "expires_at": utcnow() + timedelta(seconds=config.SESSION_EXPIRY_SECONDS),
        "status": "PENDING", "identity_attempts": 0, "samples": [], "stored": stored or [],
        "identity_verified": False, "continuity_last_checked_at": None,
        "blink_phase": "WAITING_FOR_OPEN", "open_left_score": None,
        "open_right_score": None, "closed_started_at": None,
        "blink_deadline": None, "blink_batches_received": 0,
        "verification_generation": 0, "identity_check": "idle", "anti_spoof_check": "idle",
        "anti_spoof_internal_retries": 0,
        "anti_spoof_inconclusive_reason": None,
        "verification_started_at": None,
        "db_fetch_status": "idle", "db_fetch_ms": None,
    }
    with session_lock:
        sessions[token] = session
    return session


@app.get("/health")
def health():
    database_ok = db.health_check()
    liveness_ok = not config.REQUIRE_LIVENESS or not config.BLINK_ENABLED or (blink_detector.loaded and config.LIVENESS_FINAL_IDENTITY_CHECK)
    anti_spoof_ok = not config.REQUIRE_ANTI_SPOOF or anti_spoof_detector.loaded
    overall = face_engine.loaded and database_ok and liveness_ok and anti_spoof_ok
    return {"status": "ok" if overall else "degraded", "model_loaded": face_engine.loaded, "database": database_ok, "liveness": liveness_ok, "anti_spoof": anti_spoof_ok}


@app.post("/api/session/register", dependencies=[Depends(require_company_key)])
def start_registration(body: SessionRequest):
    login_id, company_code, face_created_by, callback = validated_request(body)
    # SQL Server rows are company-owned; this service only updates existing employees.
    if db.requires_existing_employee and not db.employee_exists(login_id, company_code):
        raise HTTPException(404, "EMPLOYEE_NOT_FOUND")

    session = create_session("register", login_id, company_code, face_created_by, callback)
    
    #changed by harshit on 25 nov for getting the image with emebdings as well to be saved in database
    session["registration_image"] = None
    #added by harshit 06 nov for new variable to input from user to save in database
    '''
    if db.has_face_embedding(login_id, company_code):
        fail_registration(session, "ALREADY_REGISTERED")
        raise HTTPException(409, detail={"code": "ALREADY_REGISTERED", "session_id": session["id"], "message": "This employee already has a registered face."})
    '''
    return {"session_id": session["id"], "url": f"{config.URL_PREFIX}/register/{session['id']}"}


async def fetch_login_embeddings(
    token: str,
    login_id: str,
    company_code: str
) -> None:
    started = perf_counter()

    try:
        stored = await asyncio.to_thread(
            db.get_embeddings,
            login_id,
            company_code
        )
        status = "ready" if stored else "not_enrolled"
    except Exception:
        logger.exception("login_embedding_fetch_failed session=%s", token)
        stored, status = [], "error"

    elapsed_ms = (perf_counter() - started) * 1000.0

    with session_lock:
        session = sessions.get(token)
        if session:
            session["stored"] = stored
            session["db_fetch_status"] = status
            session["db_fetch_ms"] = elapsed_ms

    if config.DEV_MODE:
        logger.info("DB_FETCH completed_ms=%.1f", elapsed_ms)


async def await_login_embeddings(token: str, session: dict) -> list[np.ndarray]:
    task = embedding_fetch_tasks.get(token)
    if task:
        await task
    with session_lock:
        return list(session["stored"])


@app.post("/api/session/login", dependencies=[Depends(require_company_key)])
async def start_login(body: SessionRequest):
    login_id, company_code, face_created_by, callback = validated_request(body)
    session = create_session(
        "login",
        login_id,
        company_code,
        callback
    )
    session["db_fetch_status"] = "checking"
    task = asyncio.create_task(
        fetch_login_embeddings(
            session["id"],
            login_id,
            company_code
        )
    )
    embedding_fetch_tasks[session["id"]] = task
    task.add_done_callback(lambda _task, token=session["id"]: embedding_fetch_tasks.pop(token, None))
    return {"session_id": session["id"], "url": f"{config.URL_PREFIX}/login/{session['id']}"}


@app.get("/register/{token}", response_class=HTMLResponse)
def registration_page(request: Request, token: str):
    session = get_session(token, "register")
    return templates.TemplateResponse(request, "register.html", {"token": token, "login_id": session["login_id"], "minimum": config.REGISTRATION_MIN_EMBEDDINGS, "maximum": config.REGISTRATION_MAX_EMBEDDINGS, "status_interval": config.FACE_STATUS_INTERVAL_MS, "url_prefix": config.URL_PREFIX})


@app.get("/login/{token}", response_class=HTMLResponse)
def login_page(request: Request, token: str):
    session = get_session(token, "login")
    burst_frames = max(1, round(config.BLINK_BURST_FPS * config.BLINK_BURST_DURATION_MS / 1000))
    burst_frames = min(burst_frames, config.BLINK_BURST_MAX_FRAMES)
    return templates.TemplateResponse(request, "login.html", {"token": token, "login_id": session["login_id"], "status_interval": config.FACE_STATUS_INTERVAL_MS, "burst_frames": burst_frames, "burst_interval": round(1000 / config.BLINK_BURST_FPS), "dev_mode": config.DEV_MODE, "require_liveness": config.REQUIRE_LIVENESS, "require_anti_spoof": config.REQUIRE_ANTI_SPOOF, "anti_spoof_confirm_ms": config.ANTI_SPOOF_CONFIRM_MS, "anti_spoof_sample_interval_ms": config.ANTI_SPOOF_SAMPLE_INTERVAL_MS, "url_prefix": config.URL_PREFIX})


async def read_frame(image: UploadFile) -> bytes:
    if image.content_type not in {"image/jpeg", "image/webp"}:
        raise HTTPException(415, "JPEG or WebP required")
    data = await image.read(4_000_001)
    if not data or len(data) > 4_000_000:
        raise HTTPException(413, "Frame is empty or too large")
    return data


@app.post("/api/face/{token}/status")
async def face_status(token: str, image: UploadFile = File(...)):
    """Low-rate UX monitor. Actual enrollment/login still validates independently."""
    get_session(token)
    try:
        return face_engine.inspect_frame(await read_frame(image))
    except FaceError as exc:
        raise HTTPException(422, detail={"code": exc.code, "message": str(exc)}) from exc


def registration_face_matches(embedding: np.ndarray, stored: list[np.ndarray]) -> bool:
    # Enrollment rejects a match to ANY stored vector, using the login threshold.
    return any(face_engine.compare(embedding, [vector])["matched"] for vector in stored)


def fail_registration(session: dict, reason: str) -> None:
    with session_lock:
        session["status"] = "FAIL"
        session["samples"].clear()
    logger.info("registration_denied session=%s reason=%s", session["id"], reason)


@app.post("/api/register/{token}/sample")
async def registration_sample(token: str, image: UploadFile = File(...)):
    session = get_session(token, "register")
    if session["status"] != "PENDING":
        raise HTTPException(409, "Registration already completed")
    try:
        #changed by harshit on 25 nov for getting the image with emebdings as well to be saved in database
        #embedding = face_engine.extract_embedding(await read_frame(image))
        image_bytes = await read_frame(image)
        embedding = face_engine.extract_embedding(image_bytes)
    except FaceError as exc:
        raise HTTPException(422, detail={"code": exc.code, "message": str(exc)}) from exc
    with session_lock:
        if session["status"] != "PENDING":
            raise HTTPException(409, "Registration already completed")
        '''
        #commenting to skip the duplicate checking for registration, if already registered then we will not allow to register again

        if db.has_face_embedding(session["login_id"], session["company_code"]):
            fail_registration(session, "ALREADY_REGISTERED")
            raise HTTPException(409, detail={"code": "ALREADY_REGISTERED", "message": "This employee already has a registered face."})
        '''
        if registration_face_matches(embedding, db.get_all_active_embeddings()):
        # if registration_face_matches(embedding, db.get_all_active_embeddings(session["company_code"])): for stored procedure
            fail_registration(session, "FACE_ALREADY_REGISTERED")
            raise HTTPException(409, detail={"code": "FACE_ALREADY_REGISTERED", "message": "This face is already registered."})
        if any(float(np.dot(embedding, old)) >= config.ENROLLMENT_DUPLICATE_THRESHOLD for old in session["samples"]):
            raise HTTPException(422, detail={"code": "TOO_SIMILAR", "message": "Change your position slightly before the next sample."})
        if len(session["samples"]) >= config.REGISTRATION_MAX_EMBEDDINGS:
            raise HTTPException(409, "Maximum samples already captured")
        session["samples"].append(embedding)
        count = len(session["samples"])

        #changed by harshit on 25 nov for getting the image with emebdings as well to be saved in database
        # Retain only the second accepted registration image
        if count == 2:
            session["registration_image"] = image_bytes

    return {"accepted": True, "count": count, "minimum": config.REGISTRATION_MIN_EMBEDDINGS, "maximum": config.REGISTRATION_MAX_EMBEDDINGS, "can_finish": count >= config.REGISTRATION_MIN_EMBEDDINGS}


@app.post("/api/register/{token}/finish")
async def finish_registration(token: str, background: BackgroundTasks):
    session = get_session(token, "register")
    with session_lock:
        if session["status"] != "PENDING":
            raise HTTPException(409, "Registration already completed")
        if len(session["samples"]) < config.REGISTRATION_MIN_EMBEDDINGS:
            raise HTTPException(409, "Not enough accepted samples")
        try:
            #commened by harshit on 6 nov for added new variable to save in database 
            #this is the current working one
            """
            saved = db.save_registration_embeddings(
                session["login_id"],
                session["company_code"],
                session["samples"],
                registration_face_matches
            )
            """

            saved = db.save_registration_embeddings(
                session["login_id"],
                session["company_code"],
                session["samples"],
                registration_face_matches,
                session["FaceCreatedBy"],
                
                #changed by harshit on 25 nov for getting the image with emebdings as well to be saved in database
                session["registration_image"]
            )


        except RegistrationDenied as exc:
            fail_registration(session, str(exc))
            raise HTTPException(409, str(exc)) from exc
        except DatabaseEmployeeNotFound as exc:
            raise HTTPException(404, "EMPLOYEE_NOT_FOUND") from exc
        session["samples"] = []  # Do not retain unnecessary biometric data after persistence.
        session["status"] = "SUCCESS"
        snapshot = session.copy()
    background.add_task(send_callback, snapshot)
    logger.info("registration_success session=%s login_id=%s count=%s", token, session["login_id"], saved)
    return {"success": True, "login_id": session["login_id"], "embeddings_saved": saved}


def verify_anti_spoof_window(frames: list[bytes]) -> AntiSpoofSummary:
    """Validate every buffered frame and aggregate MiniFASNet observations."""
    prepared, valid_indices = [], []
    observations: list[AntiSpoofSample | None] = [None] * len(frames)
    for index, frame in enumerate(frames):
        try:
            decoded, face = face_engine.prepare_login_frame(frame)
            prepared.append((decoded, face.bbox))
            valid_indices.append(index)
        except FaceError as exc:
            reasons = {"INVALID_IMAGE": "failed_image_decode", "NO_FACE": "no_face", "MULTIPLE_FACES": "multiple_faces", "LOW_QUALITY": "low_quality", "FACE_TOO_SMALL": "face_too_small"}
            observations[index] = AntiSpoofSample("INVALID", reason=reasons.get(exc.code, exc.code.lower()))
        except (RuntimeError, ValueError, cv2.error) as exc:
            observations[index] = AntiSpoofSample("ERROR", reason=type(exc).__name__.lower())
    inference_ms = 0.0
    if prepared:
        results, inference_ms = anti_spoof_detector.predict_batch(prepared)
        for index, result in zip(valid_indices, results):
            observations[index] = result
    finalized = [item if item is not None else AntiSpoofSample("ERROR", reason="missing_prediction") for item in observations]
    if config.DEV_MODE:
        for index, sample in enumerate(finalized):
            if sample.status == "VALID" and sample.prediction is not None:
                prediction = sample.prediction
                logger.info("ANTI_SPOOF_SAMPLE index=%d valid=true class=%d real_score=%.3f probs=%s", index, int(np.argmax(prediction.probabilities)), prediction.real_score, [round(item, 6) for item in prediction.probabilities])
            else:
                logger.info("ANTI_SPOOF_SAMPLE index=%d valid=false outcome=%s reason=%s", index, sample.status, sample.reason)
    summary = anti_spoof_detector.confirm(finalized, config.ANTI_SPOOF_MIN_VALID_SAMPLES)
    return AntiSpoofSummary(summary.decision, summary.sample_count, summary.valid_sample_count, summary.median_real_score, summary.average_real_score, summary.pass_ratio, inference_ms, summary.samples)


def verify_identity_current(current_frame: bytes, stored: list[np.ndarray]) -> dict:
    """Run exactly one detector + recognizer pass for the login attempt."""
    started = perf_counter()
    embedding, detection_ms, recognition_ms = face_engine.extract_embedding_with_timings(current_frame)
    decision = face_engine.compare(embedding, stored)
    if config.DEV_MODE:
        logger.info("DETECTION current_ms=%.1f", detection_ms)
        logger.info("RECOGNITION current_ms=%.1f", recognition_ms)
        logger.info("IDENTITY total_ms=%.1f", (perf_counter() - started) * 1000.0)
    return decision


def finalize_parallel_checks_locked(session: dict) -> dict | None:
    """Advance only after all configured checks have independently passed."""
    anti_passed = not config.REQUIRE_ANTI_SPOOF or session["anti_spoof_check"] == "real"
    if session["status"] != "PENDING" or session["identity_check"] != "match" or not anti_passed:
        return None
    if config.REQUIRE_LIVENESS:
        if not config.BLINK_ENABLED or not blink_detector.loaded:
            session["status"] = "FAIL"
        else:
            reset_liveness(session, preserve_identity=True)
            session["identity_verified"] = True
            session["status"] = "WAITING_FOR_BLINK"
            now = utcnow()
            session["continuity_last_checked_at"] = now
            session["blink_deadline"] = now + timedelta(seconds=config.BLINK_TIMEOUT_SECONDS)
    else:
        session["status"] = "SUCCESS"
    if config.DEV_MODE and session["verification_started_at"] is not None:
        logger.info("FINAL total_ms=%.1f", (perf_counter() - session["verification_started_at"]) * 1000.0)
    return session.copy() if session["status"] in {"SUCCESS", "FAIL"} else None


async def run_identity_job(token: str, generation: int, current_frame: bytes) -> None:
    session = get_session(token, "login")
    started_at = session["verification_started_at"]
    try:
        stored = await await_login_embeddings(token, session)
        if not stored:
            identity_result, decision = "error", None
        else:
            decision = await asyncio.to_thread(verify_identity_current, current_frame, stored)
            identity_result = "match" if decision["matched"] else "mismatch"
    except (FaceError, RuntimeError, ValueError):
        identity_result, decision = "error", None
    if config.DEV_MODE:
        logger.info("IDENTITY completed_ms=%.1f", (perf_counter() - started_at) * 1000.0)
    snapshot = None
    with session_lock:
        if session["verification_generation"] != generation or session["status"] != "PENDING":
            return
        if identity_result == "match":
            session["identity_check"] = "match"
            if config.DEV_MODE:
                logger.info("IDENTITY_ATTEMPT count=%d result=MATCH", session["identity_attempts"] + 1)
            if session["anti_spoof_check"] == "inconclusive_exhausted":
                session["identity_check"] = "idle"
        elif identity_result == "mismatch":
            session["identity_check"] = "no_match"
            session["identity_attempts"] += 1
            if config.DEV_MODE:
                logger.info("IDENTITY_ATTEMPT count=%d result=MISMATCH", session["identity_attempts"])
            if session["identity_attempts"] >= config.LOGIN_MAX_ATTEMPTS:
                session["status"] = "FAIL"
                snapshot = session.copy()
        else:
            session["identity_check"] = "error"
            if config.DEV_MODE:
                logger.info("IDENTITY_ATTEMPT result=ERROR identity_attempt_consumed=false")
        snapshot = snapshot or finalize_parallel_checks_locked(session)
    if snapshot:
        await send_callback(snapshot)


async def run_anti_spoof_job(token: str, generation: int, frames: list[bytes], collection_ms: float) -> None:
    session = get_session(token, "login")
    started_at = session["verification_started_at"]
    task_started = perf_counter()
    try:
        result = await asyncio.to_thread(verify_anti_spoof_window, frames)
    except Exception as exc:
        logger.exception("anti_spoof_verification_failed session=%s", token)
        samples = tuple(AntiSpoofSample("ERROR", reason=type(exc).__name__.lower()) for _ in frames)
        result = AntiSpoofSummary("INCONCLUSIVE", len(frames), 0, None, None, None, 0.0, samples)
    if config.DEV_MODE:
        logger.info("ANTI_SPOOF collection_ms=%.1f", collection_ms)
        logger.info("ANTI_SPOOF inference_ms=%.1f", result.inference_ms)
        logger.info("ANTI_SPOOF total_ms=%.1f", (perf_counter() - task_started) * 1000.0)
        logger.info("ANTI_SPOOF samples=%d valid_samples=%d median=%s pass_ratio=%s result=%s", result.sample_count, result.valid_sample_count, "n/a" if result.median_real_score is None else f"{result.median_real_score:.3f}", "n/a" if result.pass_ratio is None else f"{result.pass_ratio:.2f}", result.decision)
    snapshot = None
    with session_lock:
        if session["verification_generation"] != generation or session["status"] != "PENDING":
            return
        if result.is_inconclusive:
            reasons = [sample.reason for sample in result.samples if sample.status != "VALID" and sample.reason]
            reason = max(set(reasons), key=reasons.count) if reasons else "insufficient_valid_samples"
            retry = session["anti_spoof_internal_retries"]
            session["anti_spoof_inconclusive_reason"] = reason
            if config.DEV_MODE:
                logger.info("ANTI_SPOOF result=INCONCLUSIVE identity_attempt_consumed=false")
            if retry >= config.ANTI_SPOOF_MAX_INTERNAL_RETRIES:
                session["anti_spoof_check"] = "inconclusive_exhausted"
                if session["identity_check"] == "match":
                    session["identity_check"] = "idle"
            else:
                session["anti_spoof_check"] = "inconclusive"
        elif result.is_real:
            session["anti_spoof_check"] = "real"
            snapshot = finalize_parallel_checks_locked(session)
        else:
            session["anti_spoof_check"] = "spoof"
            session["status"] = "FAIL"
            if config.DEV_MODE:
                logger.info("FINAL total_ms=%.1f", (perf_counter() - started_at) * 1000.0)
            snapshot = session.copy()
    if snapshot:
        await send_callback(snapshot)


def track_verification_task(coroutine) -> None:
    task = asyncio.create_task(coroutine)
    verification_tasks.add(task)
    task.add_done_callback(verification_tasks.discard)


@app.post("/api/login/{token}/verify/start")
async def start_parallel_verification(token: str, image: UploadFile = File(...), anti_spoof_images: list[UploadFile] | None = File(default=None), anti_spoof_collection_ms: float = Form(default=0.0)):
    session = get_session(token, "login")
    if session["status"] != "PENDING":
        return {"identity": session["identity_check"], "anti_spoof": session["anti_spoof_check"], "result": session["status"].lower()}
    if session["identity_check"] == "checking" or session["anti_spoof_check"] == "checking":
        raise HTTPException(409, "Verification is already running")
    stored = await await_login_embeddings(token, session)
    if session["db_fetch_status"] == "error":
        raise HTTPException(503, "Employee database lookup failed. Please contact the administrator.")
    if not stored:
        raise HTTPException(404, "No registered face found for this employee and company.")
    current_frame = await read_frame(image)
    anti_frames = []
    if config.REQUIRE_ANTI_SPOOF:
        if not anti_spoof_detector.loaded:
            raise HTTPException(503, "Face authenticity verification is unavailable")
        uploads = anti_spoof_images or []
        if len(uploads) != 5:
            raise HTTPException(422, "Authenticity sample must contain exactly 5 frames")
        if anti_spoof_collection_ms < config.ANTI_SPOOF_CONFIRM_MS:
            raise HTTPException(422, "Authenticity sample window is too short")
        anti_frames = [await read_frame(item) for item in uploads]
    with session_lock:
        session["verification_generation"] += 1
        generation = session["verification_generation"]
        session["identity_check"] = "checking"
        session["anti_spoof_check"] = "checking" if config.REQUIRE_ANTI_SPOOF else "disabled"
        session["anti_spoof_internal_retries"] = 0
        session["anti_spoof_inconclusive_reason"] = None
        session["verification_started_at"] = perf_counter()
    track_verification_task(run_identity_job(token, generation, current_frame))
    if config.REQUIRE_ANTI_SPOOF:
        track_verification_task(run_anti_spoof_job(token, generation, anti_frames, anti_spoof_collection_ms))
    return {"identity": "checking", "anti_spoof": session["anti_spoof_check"], "result": "pending"}


@app.post("/api/login/{token}/verify/anti-spoof/retry")
async def retry_anti_spoof(token: str, anti_spoof_images: list[UploadFile] = File(...), anti_spoof_collection_ms: float = Form(default=0.0)):
    """Collect fresh authenticity samples without restarting Buffalo identity recognition."""
    session = get_session(token, "login")
    with session_lock:
        if session["status"] != "PENDING" or session["identity_check"] != "match" or session["anti_spoof_check"] != "inconclusive":
            raise HTTPException(409, "Anti-spoof resampling is not available")
        if session["anti_spoof_internal_retries"] >= config.ANTI_SPOOF_MAX_INTERNAL_RETRIES:
            raise HTTPException(409, "Anti-spoof resampling limit reached")
    if len(anti_spoof_images) != 5:
        raise HTTPException(422, "Authenticity sample must contain exactly 5 frames")
    if anti_spoof_collection_ms < config.ANTI_SPOOF_CONFIRM_MS:
        raise HTTPException(422, "Authenticity sample window is too short")
    frames = [await read_frame(item) for item in anti_spoof_images]
    with session_lock:
        session["verification_generation"] += 1
        generation = session["verification_generation"]
        session["anti_spoof_internal_retries"] += 1
        retry = session["anti_spoof_internal_retries"]
        reason = session["anti_spoof_inconclusive_reason"] or "insufficient_valid_samples"
        session["anti_spoof_check"] = "checking"
    if config.DEV_MODE:
        logger.info("ANTI_SPOOF_RETRY retry=%d reason=%s", retry, reason)
    track_verification_task(run_anti_spoof_job(token, generation, frames, anti_spoof_collection_ms))
    return {"identity": "match", "anti_spoof": "checking", "result": "pending"}


@app.get("/api/login/{token}/verify/progress")
def parallel_verification_progress(token: str):
    session = get_session(token, "login")
    with session_lock:
        return {"identity": session["identity_check"], "anti_spoof": session["anti_spoof_check"], "result": session["status"].lower(), "attempts": session["identity_attempts"], "max_attempts": config.LOGIN_MAX_ATTEMPTS}


@app.post("/api/login/{token}/verify")
async def verify_login(token: str, background: BackgroundTasks, image: UploadFile = File(...), anti_spoof_images: list[UploadFile] | None = File(default=None)):
    session = get_session(token, "login")
    if session["status"] in {"WAITING_FOR_BLINK", "BLINK_DETECTED"}:
        return {"status": session["status"].lower()}
    if session["status"] != "PENDING":
        return {"status": session["status"].lower()}
    data = await read_frame(image)
    stored = await await_login_embeddings(token, session)
    if not stored:
        raise HTTPException(404, "NOT_ENROLLED")
    try:
        anti_spoof_result = None
        if config.REQUIRE_ANTI_SPOOF:
            if not anti_spoof_detector.loaded:
                raise HTTPException(503, "Face authenticity verification is unavailable")
            uploads = anti_spoof_images or []
            minimum_samples = int(np.ceil(config.ANTI_SPOOF_CONFIRM_MS / config.ANTI_SPOOF_SAMPLE_INTERVAL_MS)) + 1
            if not minimum_samples <= len(uploads) <= config.BLINK_BURST_MAX_FRAMES:
                raise HTTPException(422, f"Authenticity sample must contain {minimum_samples}–{config.BLINK_BURST_MAX_FRAMES} frames")
            anti_spoof_frames = [await read_frame(item) for item in uploads]
            decision, anti_spoof_result = await asyncio.gather(
                asyncio.to_thread(verify_identity_current, data, stored),
                asyncio.to_thread(verify_anti_spoof_window, anti_spoof_frames),
            )
            if config.DEV_MODE:
                logger.info("ANTI_SPOOF samples=%d valid_samples=%d median=%s average=%s pass_ratio=%s result=%s", anti_spoof_result.sample_count, anti_spoof_result.valid_sample_count, "n/a" if anti_spoof_result.median_real_score is None else f"{anti_spoof_result.median_real_score:.3f}", "n/a" if anti_spoof_result.average_real_score is None else f"{anti_spoof_result.average_real_score:.3f}", "n/a" if anti_spoof_result.pass_ratio is None else f"{anti_spoof_result.pass_ratio:.2f}", anti_spoof_result.decision)
        else:
            embedding = face_engine.extract_embedding(data)
            decision = face_engine.compare(embedding, stored)
    except FaceError as exc:
        raise HTTPException(422, detail={"code": exc.code, "message": str(exc)}) from exc
    with session_lock:
        response_status = None
        if anti_spoof_result is not None and anti_spoof_result.is_inconclusive:
            if not decision["matched"]:
                session["identity_attempts"] += 1
                if config.DEV_MODE:
                    logger.info("IDENTITY_ATTEMPT count=%d result=MISMATCH", session["identity_attempts"])
                if session["identity_attempts"] >= config.LOGIN_MAX_ATTEMPTS:
                    session["status"] = "FAIL"
            raise HTTPException(422, "ANTI_SPOOF_INCONCLUSIVE")
        if anti_spoof_result is not None and not anti_spoof_result.is_real:
            session["status"] = "FAIL"
            response_status = "fail"
        elif decision["matched"]:
            if config.REQUIRE_LIVENESS:
                if not config.BLINK_ENABLED or not blink_detector.loaded:
                    raise HTTPException(503, "Liveness verification is unavailable")
                reset_liveness(session, preserve_identity=True)
                session["identity_verified"] = True
                session["status"] = "WAITING_FOR_BLINK"
                now = utcnow()
                session["continuity_last_checked_at"] = now
                session["blink_deadline"] = now + timedelta(seconds=config.BLINK_TIMEOUT_SECONDS)
                # Seed rolling openness from the already identity-verified frame.
                try:
                    initial_eye = blink_detector.inspect(data)
                    if initial_eye.face_count == 1:
                        advance_blink_state(session, 1, initial_eye.left_score, initial_eye.right_score, now)
                except (RuntimeError, ValueError):
                    pass
            else:
                session["status"] = "SUCCESS"
        else:
            session["identity_attempts"] += 1
            if session["identity_attempts"] >= config.LOGIN_MAX_ATTEMPTS:
                session["status"] = "FAIL"
        terminal = session["status"] in {"SUCCESS", "FAIL"}
        snapshot = session.copy()
        attempts = session["identity_attempts"]
    if terminal:
        background.add_task(send_callback, snapshot)
        logger.info("verification_terminal session=%s login_id=%s result=%s", token, session["login_id"], session["status"])
    # Similarity scores remain server-side; the browser only receives the decision.
    authenticity = None if anti_spoof_result is None else ("confirmed" if anti_spoof_result.is_real else "failed")
    return {"status": response_status or session["status"].lower(), "attempts": attempts, "max_attempts": config.LOGIN_MAX_ATTEMPTS, "authenticity": authenticity}


def reset_liveness(session: dict, preserve_identity: bool) -> None:
    """Discard every partial blendshape blink after an interruption."""
    session.update({
        "blink_phase": "WAITING_FOR_OPEN", "open_left_score": None,
        "open_right_score": None, "closed_started_at": None,
        "blink_deadline": None, "blink_batches_received": 0,
        "continuity_last_checked_at": None,
    })
    if not preserve_identity:
        session["identity_verified"] = False
        session["status"] = "PENDING"
    elif session.get("identity_verified"):
        session["status"] = "WAITING_FOR_BLINK"


def advance_blink_state(session: dict, face_count: int, left_score: float | None, right_score: float | None, now: datetime) -> dict:
    """OPEN → CLOSED → OPEN using Face Landmarker eyeBlink blendshape scores."""
    if face_count != 1 or left_score is None or right_score is None:
        reset_liveness(session, preserve_identity=True)
        session["blink_deadline"] = now + timedelta(seconds=config.BLINK_TIMEOUT_SECONDS)
        return {"blink_detected": False, "face_status": "NO_FACE" if face_count == 0 else "MULTIPLE_FACES", "timed_out": False}

    timed_out = session["blink_deadline"] is not None and now >= session["blink_deadline"]
    if timed_out:
        session["blink_phase"] = "WAITING_FOR_OPEN"
        session["closed_started_at"] = None
        session["blink_deadline"] = now + timedelta(seconds=config.BLINK_TIMEOUT_SECONDS)

    both_open = left_score <= config.BLINK_OPEN_SCORE and right_score <= config.BLINK_OPEN_SCORE
    if session["blink_phase"] == "WAITING_FOR_OPEN" and both_open:
        session["open_left_score"], session["open_right_score"] = left_score, right_score
        session["blink_phase"] = "WAITING_FOR_CLOSE"
    elif session["blink_phase"] == "WAITING_FOR_CLOSE":
        if both_open:
            # Track the current ordinary open pose without a calibration phase.
            session["open_left_score"], session["open_right_score"] = left_score, right_score
        average_score = (left_score + right_score) / 2.0
        stronger, weaker = max(left_score, right_score), min(left_score, right_score)
        if left_score >= right_score:
            weaker_rise = right_score - session["open_right_score"]
        else:
            weaker_rise = left_score - session["open_left_score"]
        glasses_tolerant_closed = (
            stronger >= config.BLINK_STRONG_CLOSED_SCORE
            and average_score >= config.BLINK_AVERAGE_CLOSED_SCORE
            and weaker >= config.BLINK_SECOND_EYE_MIN_SCORE
            and weaker_rise >= config.BLINK_SECOND_EYE_MIN_RISE
        )
        if glasses_tolerant_closed:
            session["blink_phase"] = "WAITING_FOR_REOPEN"
            session["closed_started_at"] = now
            if config.DEV_MODE:
                logger.info("BLINK left=%.2f right=%.2f weaker_rise=%.2f state=CLOSED", left_score, right_score, weaker_rise)
    elif session["blink_phase"] == "WAITING_FOR_REOPEN":
        closed_ms = (now - session["closed_started_at"]).total_seconds() * 1000.0
        if both_open:
            if config.BLINK_MIN_DURATION_MS <= closed_ms <= config.BLINK_MAX_DURATION_MS:
                session["blink_phase"] = "BLINK_DETECTED"
                session["status"] = "BLINK_DETECTED"
                if config.DEV_MODE:
                    logger.info("BLINK left=%.2f right=%.2f state=REOPENED duration=%.0fms result=CONFIRMED", left_score, right_score, closed_ms)
                return {"blink_detected": True, "face_status": "READY", "timed_out": timed_out}
            session["blink_phase"] = "WAITING_FOR_CLOSE"
            session["closed_started_at"] = None
        elif closed_ms > config.BLINK_MAX_DURATION_MS:
            session["blink_phase"] = "WAITING_FOR_OPEN"
            session["closed_started_at"] = None
    return {"blink_detected": False, "face_status": "READY", "timed_out": timed_out}


def identity_matches_frame(image_bytes: bytes, stored: list[np.ndarray]) -> bool | None:
    """Use the unchanged Buffalo embedding/matching policy for continuity checks."""
    try:
        return bool(face_engine.compare(face_engine.extract_embedding(image_bytes), stored)["matched"])
    except (FaceError, RuntimeError, ValueError):
        return None


def invalidate_changed_identity(session: dict) -> bool:
    """Return True when the normal identity-attempt limit becomes terminal."""
    session["identity_attempts"] += 1
    reset_liveness(session, preserve_identity=False)
    if session["identity_attempts"] >= config.LOGIN_MAX_ATTEMPTS:
        session["status"] = "FAIL"
        return True
    return False


def process_blink_batch(session: dict, observations: list[BlinkObservation], started_at: datetime, frame_interval_ms: int) -> tuple[int | None, dict]:
    """Process chronological blendshape observations; return the reopening index."""
    result = {"blink_detected": False, "face_status": "READY", "timed_out": False}
    for index, observation in enumerate(observations):
        observed_at = started_at + timedelta(milliseconds=frame_interval_ms * index)
        result = advance_blink_state(session, observation.face_count, observation.left_score, observation.right_score, observed_at)
        if observation.face_count != 1:
            # One invalid frame invalidates the complete burst; do not join a
            # partial blink across a no-face/multiple-face interruption.
            return None, result
        if result["blink_detected"]:
            return index, result
    return None, result


@app.post("/api/login/{token}/blink-burst")
async def monitor_blink_burst(token: str, background: BackgroundTasks, images: list[UploadFile] = File(...)):
    """Process one locally captured frame burst, then perform final Buffalo verification."""
    session = get_session(token, "login")
    if session["status"] != "WAITING_FOR_BLINK":
        return {"status": session["status"].lower()}
    if not blink_detector.loaded:
        raise HTTPException(503, "Liveness verification is unavailable")
    if not 2 <= len(images) <= config.BLINK_BURST_MAX_FRAMES:
        raise HTTPException(422, f"Blink burst must contain 2–{config.BLINK_BURST_MAX_FRAMES} frames")
    frames, total_bytes = [], 0
    for image in images:
        frame = await read_frame(image)
        total_bytes += len(frame)
        if total_bytes > 20_000_000:
            raise HTTPException(413, "Blink burst is too large")
        frames.append(frame)
    try:
        observations = [blink_detector.inspect(frame) for frame in frames]
    except ValueError as exc:
        raise HTTPException(422, "Invalid webcam frame in blink burst") from exc

    invalid = next((item for item in observations if item.face_count != 1), None)
    if invalid is not None:
        with session_lock:
            reset_liveness(session, preserve_identity=True)
            session["blink_deadline"] = utcnow() + timedelta(seconds=config.BLINK_TIMEOUT_SECONDS)
            session["continuity_last_checked_at"] = None
        face_status_value = "NO_FACE" if invalid.face_count == 0 else "MULTIPLE_FACES"
        return {"status": "waiting_for_blink", "face_status": face_status_value, "timed_out": False}

    now = utcnow()
    with session_lock:
        first_batch = session["blink_batches_received"] == 0
        session["blink_batches_received"] += 1
        last_check = session["continuity_last_checked_at"]
    continuity_due = last_check is None or (now - last_check).total_seconds() * 1000 >= config.IDENTITY_CONTINUITY_INTERVAL_MS
    # The pre-verification rolling buffer is checked at its start and midpoint.
    # Later small incremental batches run Buffalo only when the 500 ms interval is due.
    continuity_indices = sorted({0, len(frames) // 2}) if first_batch else ([0] if continuity_due else [])
    continuity_results = [identity_matches_frame(frames[index], session["stored"]) for index in continuity_indices]
    if any(result is None for result in continuity_results):
        with session_lock:
            reset_liveness(session, preserve_identity=True)
            session["blink_deadline"] = utcnow() + timedelta(seconds=config.BLINK_TIMEOUT_SECONDS)
        return {"status": "waiting_for_blink", "reason": "IDENTITY_CHECK_INCONCLUSIVE"}
    if any(result is False for result in continuity_results):
        with session_lock:
            terminal = invalidate_changed_identity(session)
            snapshot = session.copy()
        if terminal:
            background.add_task(send_callback, snapshot)
            return {"status": "fail", "reason": "IDENTITY_CHANGED"}
        return {"status": "identity_changed", "reason": "IDENTITY_CHANGED", "attempts": session["identity_attempts"], "max_attempts": config.LOGIN_MAX_ATTEMPTS}

    frame_interval_ms = round(1000 / config.BLINK_BURST_FPS)
    with session_lock:
        reopened_index, result = process_blink_batch(session, observations, utcnow(), frame_interval_ms)
        if continuity_indices:
            session["continuity_last_checked_at"] = now
        current_status = session["status"].lower()
    if reopened_index is None:
        return {"status": current_status, **result}

    # The exact reopening frame must still match the claimed employee.
    final_identity_result = identity_matches_frame(frames[reopened_index], session["stored"])
    if final_identity_result is None:
        with session_lock:
            reset_liveness(session, preserve_identity=True)
            session["blink_deadline"] = utcnow() + timedelta(seconds=config.BLINK_TIMEOUT_SECONDS)
        return {"status": "waiting_for_blink", "reason": "FINAL_IDENTITY_INCONCLUSIVE"}
    if not config.LIVENESS_FINAL_IDENTITY_CHECK or final_identity_result is False:
        with session_lock:
            terminal = invalidate_changed_identity(session)
            snapshot = session.copy()
        if terminal:
            background.add_task(send_callback, snapshot)
            return {"status": "fail", "reason": "FINAL_IDENTITY_MISMATCH"}
        return {"status": "identity_changed", "reason": "FINAL_IDENTITY_MISMATCH", "attempts": session["identity_attempts"], "max_attempts": config.LOGIN_MAX_ATTEMPTS}
    with session_lock:
        session["status"] = "SUCCESS"
        snapshot = session.copy()
    background.add_task(send_callback, snapshot)
    logger.info("verification_terminal session=%s login_id=%s result=SUCCESS", token, session["login_id"])
    return {"status": "success", "blink_detected": True}


@app.get("/api/session/{session_id}/result", dependencies=[Depends(require_company_key)])
def session_result(session_id: str):
    clean_expired()
    with session_lock:
        session = sessions.get(session_id)
        if not session:
            raise HTTPException(404, "Session not found")
        pending_states = {"PENDING", "WAITING_FOR_BLINK", "BLINK_DETECTED"}
        return {"status": "pending"} if session["status"] in pending_states else {"status": "complete", "result": session["status"].lower()}


@app.get("/api/admin/config", dependencies=[Depends(require_admin_key)])
def get_admin_config():
    return config.public_runtime_config()


@app.patch("/api/admin/config", dependencies=[Depends(require_admin_key)])
def patch_admin_config(changes: dict):
    try:
        return config.update_runtime_config(changes)
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/admin/errors", dependencies=[Depends(require_admin_key)])
def admin_errors():
    return {"errors": list(recent_errors)}


@app.get("/", response_class=HTMLResponse)
def dev_home():
    if not config.DEV_MODE:
        raise HTTPException(404)
    return """<h1>Face Verification Development Service</h1><p>Use the documented PowerShell commands in README.md to create a registration or login session.</p><p><a href='/docs'>API documentation</a></p>"""

# print("Login ID:", repr(login_id))
# print("Company Code:", repr(company_code))
# print("Embedding bytes:", len(vectors.tobytes()))
# print("Embedding dtype:", vectors.dtype)
# print("Embedding shape:", vectors.shape)


# print("Company Code:", repr(self.table))

