# Face verification service

A small FastAPI service for enrolling and verifying employee faces with the project-local InsightFace `buffalo_l` model. Browser images exist only in memory; the database stores normalized 512-value `float32` embeddings.

Both webcam pages send a compressed status frame every 500 ms so capture/verification is enabled only while exactly one face is visible. On login, the browser starts an in-memory rolling two-second frame buffer at 30 FPS as soon as exactly one valid face is present, so Buffalo identity verification and blink capture overlap. After the initial identity match, the current buffer is uploaded immediately and fresh frames continue in small batches until MediaPipe Face Landmarker finds an `eyeBlinkLeft`/`eyeBlinkRight` OPEN → CLOSED → OPEN sequence. Buffalo checks continuity in the buffered frames and checks the exact reopening frame again before success. Frames are never persisted.

This is basic active blink liveness and protects identity continuity during the challenge; it is not complete anti-spoofing against a suitable prerecorded video of the legitimate user. Development diagnostics are written only to sanitized server logs and are never displayed on the login page.

## Files and editing guide

- `config.py`: **edit this** for thresholds and normal behaviour. Use `.env` for deployment values and secrets.
- `database.py`: contains the SQLite/SQL Server adapter. Keep its public method interface stable.
- `face_engine.py`: face decoding, quality checks, and matching; usually do not edit its internals.
- `liveness.py`: MediaPipe Face Landmarker blendshape extraction only; the login state machine remains server-side in `app.py`.
- `security.py`: API keys, tokens, callback validation; usually do not edit without review.
- `app.py`: API/session orchestration; routes and state transitions should be changed carefully.
- `templates/`: CSS/text are safe to customize; keep HTML IDs, endpoint URLs, and server-side matching logic intact.
- `start_server.py`: server launcher.

## Run locally

```powershell
cd D:\camera_env
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python start_server.py
```

For direct local development set `URL_PREFIX=` and open `http://127.0.0.1:8000/docs`. Browser cameras work on localhost; production camera access should use HTTPS through IIS.

Create a registration session:

```powershell
$headers = @{ 'X-API-Key' = 'replace-with-a-long-random-company-key' }
$body = @{ login_id = 'EMP001' } | ConvertTo-Json
$r = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/session/register -Headers $headers -ContentType application/json -Body $body
Start-Process ("http://127.0.0.1:8000" + $r.url)
```

After capturing 3–5 samples and finishing, create a login session by changing the URL to `/api/session/login`. Poll a result with `GET /api/session/{session_id}/result` and the same company API key. Optional `callback_url` can be included in either session request.

Important endpoints: `GET /health`, `POST /api/session/register`, `POST /api/session/login`, `GET /api/session/{id}/result`, and admin-key-protected `GET/PATCH /api/admin/config` plus `GET /api/admin/errors`. Interactive API documentation is at `/docs`.

`DB_MODE=sqlserver` uses Windows Integrated Authentication and updates the existing active employee row in `m_userCreadential`. All 3–5 enrollment vectors are packed contiguously into its single `Face_Embedding` `VARBINARY(MAX)` value. A registration LoginId must already exist and be active; this service never inserts company employee rows. Set `DB_MODE=sqlite` to use the local `dev.db` fallback. Never commit `.env` or real secrets.

For a real registration test, substitute an existing active LoginId:

```powershell
$headers = @{ 'X-API-Key' = 'replace-with-a-long-random-company-key' }
$body = @{ login_id = 'EXISTING_LOGIN_ID' } | ConvertTo-Json
$r = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/session/register -Headers $headers -ContentType application/json -Body $body
Start-Process ("http://127.0.0.1:8000" + $r.url)
```

## Windows Server/IIS deployment

For this deployment, keep Uvicorn private at `http://127.0.0.1:8000`, set `URL_PREFIX=/facelogin`, and let IIS expose `http(s)://172.23.1.33/facelogin/`. IIS must strip `/facelogin` when proxying to Uvicorn. Uvicorn remains plain HTTP (`USE_HTTPS=false`) because IIS terminates public HTTPS.

Use strong separate API keys and `DEV_MODE=false` on the VM. The Task Scheduler action can use `D:\camera_env\venv\Scripts\pythonw.exe` with argument `D:\camera_env\start_server.py` and working directory `D:\camera_env`. Startup and runtime logging is written to `D:\camera_env\logs\service.log`. No IIS, Task Scheduler, or OS service configuration is installed automatically.
