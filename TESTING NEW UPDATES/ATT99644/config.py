"""Central settings.

SAFE TO EDIT: values in the first section tune normal application behaviour.
DEPLOYMENT ONLY: secrets and connection details should be set in .env, not here.
INTERNAL: the runtime override helpers at the bottom are used by the admin API.
"""
from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).lower() in {"1", "true", "yes", "on"}


def _url_prefix(name: str = "URL_PREFIX") -> str:
    """Return an empty prefix or one normalized absolute URL path."""
    raw = os.getenv(name, "").strip()
    if not raw or raw == "/":
        return ""
    normalized = "/" + raw.strip("/")
    if any(part in {".", ".."} for part in normalized.split("/")) or any(char in normalized for char in "?#\\"):
        raise ValueError(f"{name} must be a simple URL path such as /facelogin")
    return normalized


# === SAFE TO EDIT: ordinary tuning values ===
APP_HOST = os.getenv("APP_HOST", "127.0.0.1")
APP_PORT = int(os.getenv("APP_PORT", "8000"))
URL_PREFIX = _url_prefix()
USE_HTTPS = _bool("USE_HTTPS", False)
SSL_CERT_FILE = os.getenv("SSL_CERT_FILE", "").strip()
SSL_KEY_FILE = os.getenv("SSL_KEY_FILE", "").strip()
FACE_MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.50"))  # Calibrate on real cameras/users.
MIN_MATCHING_EMBEDDINGS = int(os.getenv("MIN_MATCHING_EMBEDDINGS", "2"))
MIN_FACE_SIZE = int(os.getenv("MIN_FACE_SIZE", "130"))
MIN_DETECTION_SCORE = float(os.getenv("MIN_DETECTION_SCORE", "0.70"))
FACE_DETECTION_SIZE = int(os.getenv("FACE_DETECTION_SIZE", "320"))
BLUR_THRESHOLD = float(os.getenv("BLUR_THRESHOLD", "60.0"))
REGISTRATION_MIN_EMBEDDINGS = int(os.getenv("REGISTRATION_MIN_EMBEDDINGS", "3"))
REGISTRATION_MAX_EMBEDDINGS = int(os.getenv("REGISTRATION_MAX_EMBEDDINGS", "5"))
REGISTRATION_REPLACE_EXISTING = _bool("REGISTRATION_REPLACE_EXISTING", True)
ENROLLMENT_DUPLICATE_THRESHOLD = float(os.getenv("ENROLLMENT_DUPLICATE_THRESHOLD", "0.995"))
LOGIN_MAX_ATTEMPTS = int(os.getenv("LOGIN_MAX_ATTEMPTS", "5"))
SESSION_EXPIRY_SECONDS = int(os.getenv("SESSION_EXPIRY_SECONDS", "300"))
CALLBACK_TIMEOUT = float(os.getenv("CALLBACK_TIMEOUT", "5"))
FACE_STATUS_INTERVAL_MS = int(os.getenv("FACE_STATUS_INTERVAL_MS", "500"))
REQUIRE_LIVENESS = _bool("REQUIRE_LIVENESS", True)
REQUIRE_ANTI_SPOOF = _bool("REQUIRE_ANTI_SPOOF", True)
ANTI_SPOOF_THRESHOLD = float(os.getenv("ANTI_SPOOF_THRESHOLD", "0.70"))
ANTI_SPOOF_CONFIRM_MS = int(os.getenv("ANTI_SPOOF_CONFIRM_MS", "200"))
ANTI_SPOOF_MIN_PASS_RATIO = float(os.getenv("ANTI_SPOOF_MIN_PASS_RATIO", "0.70"))
ANTI_SPOOF_MIN_VALID_SAMPLES = int(os.getenv("ANTI_SPOOF_MIN_VALID_SAMPLES", "5"))
ANTI_SPOOF_MAX_INTERNAL_RETRIES = int(os.getenv("ANTI_SPOOF_MAX_INTERNAL_RETRIES", "3"))
ANTI_SPOOF_SAMPLE_INTERVAL_MS = int(os.getenv("ANTI_SPOOF_SAMPLE_INTERVAL_MS", "50"))
BLINK_ENABLED = _bool("BLINK_ENABLED", True)
BLINK_STRONG_CLOSED_SCORE = float(os.getenv("BLINK_STRONG_CLOSED_SCORE", "0.60"))
BLINK_AVERAGE_CLOSED_SCORE = float(os.getenv("BLINK_AVERAGE_CLOSED_SCORE", "0.50"))
BLINK_SECOND_EYE_MIN_SCORE = float(os.getenv("BLINK_SECOND_EYE_MIN_SCORE", "0.25"))
BLINK_SECOND_EYE_MIN_RISE = float(os.getenv("BLINK_SECOND_EYE_MIN_RISE", "0.12"))
BLINK_OPEN_SCORE = float(os.getenv("BLINK_OPEN_SCORE", "0.40"))
BLINK_MIN_DURATION_MS = int(os.getenv("BLINK_MIN_DURATION_MS", "30"))
BLINK_MAX_DURATION_MS = int(os.getenv("BLINK_MAX_DURATION_MS", "700"))
BLINK_TIMEOUT_SECONDS = float(os.getenv("BLINK_TIMEOUT_SECONDS", "10"))
BLINK_BURST_FPS = int(os.getenv("BLINK_BURST_FPS", "30"))
BLINK_BURST_DURATION_MS = int(os.getenv("BLINK_BURST_DURATION_MS", "2000"))
BLINK_BURST_MAX_FRAMES = int(os.getenv("BLINK_BURST_MAX_FRAMES", "60"))
IDENTITY_CONTINUITY_INTERVAL_MS = int(os.getenv("IDENTITY_CONTINUITY_INTERVAL_MS", "500"))
LIVENESS_FINAL_IDENTITY_CHECK = _bool("LIVENESS_FINAL_IDENTITY_CHECK", True)
DEV_MODE = _bool("DEV_MODE", True)
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# === DEPLOYMENT ONLY: use .env; do not commit real secrets ===
COMPANY_API_KEY = os.getenv("COMPANY_API_KEY", "dev-company-key")
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "dev-admin-key")
DB_MODE = os.getenv("DB_MODE", "sqlite")
DB_URL = os.getenv("DB_URL", f"sqlite:///{(ROOT / 'dev.db').as_posix()}")
DB_SERVER = os.getenv("DB_SERVER", "10.0.2.152")
# DB_NAME = os.getenv("DB_NAME", "Flyhigh_Roy")
DB_NAME = os.getenv("DB_NAME", "Flyhigh")
DB_USER = os.getenv("DB_USER", "sqlservice")
DB_PASSWORD = os.getenv("DB_PASSWORD", "Frankf!nn@123$")

DB_DRIVER = os.getenv("DB_DRIVER", "ODBC Driver 17 for SQL Server")
DB_TRUSTED_CONNECTION = _bool("DB_TRUSTED_CONNECTION", True)
DB_CONNECTION_TIMEOUT = int(os.getenv("DB_CONNECTION_TIMEOUT", "55000"))
MODEL_ROOT = Path(os.getenv("MODEL_ROOT", str(ROOT / "models")))
MODEL_NAME = os.getenv("MODEL_NAME", "buffalo_l")
FACE_LANDMARKER_MODEL_PATH = Path(os.getenv("FACE_LANDMARKER_MODEL_PATH", str(ROOT / "models" / "face_landmarker.task")))
ANTI_SPOOF_MODEL_PATH = Path(os.getenv("ANTI_SPOOF_MODEL_PATH", str(ROOT / "models" / "minifasnet_v2.onnx")))

# Company schema names. Only database.py interprets these values.
# DB_TABLE = os.getenv("DB_TABLE", "m_userCreadential") // commeted by subodh on 3 nov 2026
# DB_TABLE = os.getenv("DB_TABLE", "m_Faculty")// commeted by subodh on 3 nov 2026

input_company_code = 'hello'

# DB_TABLE = os.getenv("DB_TABLE", "flyhigh.dbo.m_Faculty")
DB_TABLEFiat = os.getenv("DB_TABLE", "flyhigh.dbo.m_Faculty")
DB_TABLEFivt = os.getenv("DB_TABLE", "fivt.dbo.m_Faculty")

DB_LOGIN_ID_COLUMN = os.getenv("DB_LOGIN_ID_COLUMN", "FacultyCode")
#DB_COMPANY_CODE_COLUMN = os.getenv("DB_COMPANY_CODE_COLUMN", "CompanyCode")
DB_COMPANY_CODE_PROCEDURE = os.getenv(
    "DB_COMPANY_CODE_PROCEDURE",
    "proc_GetUserCredentialFace"
)
DB_EMPLOYEE_NAME_COLUMN = os.getenv("DB_EMPLOYEE_NAME_COLUMN", "first_name")
DB_EMBEDDING_COLUMN = os.getenv("DB_EMBEDDING_COLUMN", "Face_Embedding")
DB_ACTIVE_COLUMN = os.getenv("DB_ACTIVE_COLUMN", "Active")
DB_CREATED_AT_COLUMN = os.getenv("DB_CREATED_AT_COLUMN", "Created_At")

RUNTIME_EDITABLE = {
    "FACE_MATCH_THRESHOLD": (float, 0.0, 1.0),
    "MIN_MATCHING_EMBEDDINGS": (int, 1, 10),
    "REGISTRATION_MIN_EMBEDDINGS": (int, 1, 10),
    "REGISTRATION_MAX_EMBEDDINGS": (int, 1, 10),
    "LOGIN_MAX_ATTEMPTS": (int, 1, 20),
}


def public_runtime_config() -> dict:
    """INTERNAL: returns only the deliberately safe admin allowlist."""
    return {name: globals()[name] for name in RUNTIME_EDITABLE}


def update_runtime_config(changes: dict) -> dict:
    """INTERNAL: validate and apply in-memory changes (reset on restart)."""
    unknown = set(changes) - RUNTIME_EDITABLE.keys()
    if unknown:
        raise ValueError(f"Setting(s) are not runtime-editable: {', '.join(sorted(unknown))}")
    converted = {}
    for name, value in changes.items():
        cast, low, high = RUNTIME_EDITABLE[name]
        if cast is int and isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")
        converted[name] = cast(value)
        if not low <= converted[name] <= high:
            raise ValueError(f"{name} must be between {low} and {high}")
    prospective = public_runtime_config() | converted
    if prospective["REGISTRATION_MIN_EMBEDDINGS"] > prospective["REGISTRATION_MAX_EMBEDDINGS"]:
        raise ValueError("Registration minimum cannot exceed maximum")
    globals().update(converted)
    return public_runtime_config()
