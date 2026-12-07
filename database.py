"""Database adapter for SQLite development and the company SQL Server.

PUBLIC INTERFACE — keep stable: initialize, get_embeddings, save_embeddings,
employee_exists, and health_check.
Only normalized float32 embeddings are stored; webcam images are never stored.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import logging
import re
from typing import Callable

import numpy as np
import pyodbc
from sqlalchemy import (
    Column,
    DateTime,
    Integer,
    LargeBinary,
    String,
    create_engine,
    delete,
    select,
)
from sqlalchemy.orm import declarative_base, sessionmaker

import config

logger = logging.getLogger("face-service.database")
Base = declarative_base()


class DatabaseEmployeeNotFound(LookupError):
    """The company owns employee rows; this service must not insert a missing one."""


class RegistrationDenied(ValueError):
    """Registration must not replace an enrollment or enroll a duplicate person."""


class FaceEmbeddingRow(Base):
    """SQLite-only development schema (one row per embedding)."""

    __tablename__ = "face_embeddings"

    id = Column(Integer, primary_key=True)
    login_id = Column(String(128), nullable=False, index=True)
    embedding = Column(LargeBinary, nullable=False)
    model = Column(String(64), nullable=False, default=config.MODEL_NAME)
    created_at = Column(DateTime(timezone=True), nullable=False)


def _quoted_identifier(value: str) -> str:
    """Validate configured SQL identifiers; query values use parameters."""
    parts = value.split(".")
    if not parts or any(
        not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", part) for part in parts
    ):
        raise ValueError(f"Invalid configured SQL identifier: {value!r}")
    return ".".join(f"[{part}]" for part in parts)


class Database:
    # SQL Server employee reads are performed only through this procedure.
    DEFAULT_EMPLOYEE_PROCEDURE = "dbo.proc_GetUserCredentialFace"

    def __init__(self, url: str | None = None):
        # Passing a URL explicitly preserves the isolated SQLite test API.
        self.mode = "sqlite" if url is not None else config.DB_MODE.lower()
        self.engine = None
        self.Session = None

        if self.mode == "sqlite":
            sqlite_url = url or config.DB_URL
            kwargs = (
                {"connect_args": {"check_same_thread": False}}
                if sqlite_url.startswith("sqlite")
                else {"pool_pre_ping": True}
            )
            self.engine = create_engine(sqlite_url, **kwargs)
            self.Session = sessionmaker(bind=self.engine, expire_on_commit=False)

        elif self.mode == "sqlserver":
            # DB_TABLE and employee-column configuration are deliberately not
            # used. The stored procedure is now the source of employee records.
            self.company_code_procedure = _quoted_identifier(
                self.DEFAULT_EMPLOYEE_PROCEDURE
            )
        else:
            raise ValueError("DB_MODE must be 'sqlite' or 'sqlserver'")

    @property
    def requires_existing_employee(self) -> bool:
        return self.mode == "sqlserver"

    def _connect_sqlserver(self):
        """Create a fresh SQL Server connection per operation."""
        connection_string = (
            f"DRIVER={{{config.DB_DRIVER}}};"
            f"SERVER=tcp:{config.DB_SERVER},1433;"
            f"DATABASE={config.DB_NAME};"
            f"UID={config.DB_USER};"
            f"PWD={config.DB_PASSWORD};"
            "Trusted_Connection=no;"
            "Encrypt=yes;"
            "TrustServerCertificate=yes;"
        )
        return pyodbc.connect(
            connection_string, timeout=config.DB_CONNECTION_TIMEOUT
        )

    def _fetch_company_employees(self, company_code: str, connection=None) -> list[dict]:
        """
        Return the employee rows supplied by proc_GetUserCredentialFace.

        The returned dictionaries use the exact column names from the procedure.
        Column lookup elsewhere is case/underscore insensitive, so the procedure
        can expose names such as FacultyCode or loginid without changing callers.
        """
        owns_connection = connection is None
        if owns_connection:
            connection = self._connect_sqlserver()

        try:
            cursor = connection.cursor()
            sql = f"EXEC {self.company_code_procedure} @company_code = ?"
            cursor.execute(sql, company_code)

            if cursor.description is None:
                raise RuntimeError(
                    f"{self.company_code_procedure} did not return an employee result set"
                )

            columns = [column[0] for column in cursor.description]
            return [
                dict(zip(columns, row))
                for row in cursor.fetchall()
            ]
        finally:
            if owns_connection:
                connection.close()

    @staticmethod
    def _normalise_column_name(name: str) -> str:
        return "".join(character.lower() for character in str(name) if character.isalnum())

    @classmethod
    def _row_value(cls, row: dict, *names, default=None):
        """Get a procedure result column without depending on its casing/spelling."""
        wanted = {cls._normalise_column_name(name) for name in names}
        for column, value in row.items():
            if cls._normalise_column_name(column) in wanted:
                return value
        return default

    @classmethod
    def _employee_login_id(cls, row: dict):
        return cls._row_value(
            row, "FacultyCode", "loginid", "login_id", "loginId",
            "employee_code", "employee_id"
        )

    @classmethod
    def _employee_embedding(cls, row: dict):
        return cls._row_value(
            row, "Face_Embedding", "face_embeding", "face_embedding",
            "embedding", "faceEmbedding"
        )

    @classmethod
    def _employee_is_active(cls, row: dict) -> bool:
        # If the procedure does not expose an active/status column, its result
        # set is treated as the authoritative eligible employee list.
        marker = object()
        value = cls._row_value(
            row, "is_active", "active", "active_status", "status",
            "isactive", default=marker
        )
        if value is marker or value is None:
            return True
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "active", "y"}
        return bool(value)

    @classmethod
    def _find_employee(cls, employees: list[dict], login_id: str):
        wanted = str(login_id).strip().casefold()
        return next(
            (
                row for row in employees
                if str(cls._employee_login_id(row) or "").strip().casefold() == wanted
            ),
            None,
        )

    def initialize(self) -> None:
        """Create the local schema only; never modify the company-owned SQL schema."""
        if self.mode == "sqlite":
            Base.metadata.create_all(self.engine)

    @staticmethod
    def _validated_matrix(embeddings: list[np.ndarray]) -> np.ndarray:
        if not embeddings:
            raise ValueError("At least one embedding is required")

        vectors = []
        for item in embeddings:
            vector = np.asarray(item, dtype=np.float32)
            if vector.shape != (512,) or not np.isfinite(vector).all():
                raise ValueError(
                    "Every embedding must be finite float32 with shape (512,)"
                )
            norm = float(np.linalg.norm(vector))
            if norm <= 0:
                raise ValueError("Embedding cannot be a zero vector")
            vectors.append(vector / norm)

        return np.ascontiguousarray(np.stack(vectors), dtype=np.float32)

    @classmethod
    def _serialize_embeddings(cls, embeddings: list[np.ndarray]) -> bytes:
        return cls._validated_matrix(embeddings).tobytes()

    @staticmethod
    def _deserialize_embeddings(data: bytes) -> list[np.ndarray]:
        flat = np.frombuffer(bytes(data), dtype=np.float32)
        if flat.size == 0 or flat.size % 512 != 0 or not np.isfinite(flat).all():
            raise ValueError("Stored embedding blob is malformed")

        matrix = flat.reshape(-1, 512).copy()
        norms = np.linalg.norm(matrix, axis=1)
        if np.any(norms <= 0) or not np.isfinite(norms).all():
            raise ValueError("Stored embedding blob contains a zero vector")

        matrix /= norms[:, None]
        return [row.astype(np.float32, copy=True) for row in matrix]

    @classmethod
    def _to_bytes(cls, embedding: np.ndarray) -> bytes:
        """Backward-compatible single-vector helper used by local tests."""
        return cls._serialize_embeddings([embedding])

    @classmethod
    def _from_bytes(cls, data: bytes) -> np.ndarray:
        vectors = cls._deserialize_embeddings(data)
        if len(vectors) != 1:
            raise ValueError("Expected exactly one stored embedding")
        return vectors[0]

    def get_embeddings(
        self, login_id: str, company_code: str
    ) -> list[np.ndarray]:
        if self.mode == "sqlite":
            with self.Session() as session:
                rows = session.scalars(
                    select(FaceEmbeddingRow).where(
                        FaceEmbeddingRow.login_id == login_id
                    )
                ).all()
            return [self._from_bytes(row.embedding) for row in rows]

        try:
            employees = self._fetch_company_employees(company_code)
            row = self._find_employee(employees, login_id)
            embedding = self._employee_embedding(row) if row is not None else None
            if embedding is None:
                logger.warning(
                    "employee_embedding_empty login_id=%s company_code=%s",
                    login_id, company_code,
                )
                return []
            return self._deserialize_embeddings(embedding)
        except (TypeError, ValueError, IndexError):
            logger.exception("employee_embedding_read_failed login_id=%s", login_id)
            return []

    def save_embeddings(
        self,
        login_id: str,
        company_code: str,
        embeddings: list[np.ndarray],
        replace: bool = True,
    ) -> int:
        new_vectors = self._validated_matrix(embeddings)

        if self.mode == "sqlite":
            payloads = [self._to_bytes(item) for item in new_vectors]
            with self.Session.begin() as session:
                if replace:
                    session.execute(
                        delete(FaceEmbeddingRow).where(
                            FaceEmbeddingRow.login_id == login_id
                        )
                    )
                now = datetime.now(timezone.utc)
                session.add_all(
                    FaceEmbeddingRow(
                        login_id=login_id,
                        embedding=payload,
                        model=config.MODEL_NAME,
                        created_at=now,
                    )
                    for payload in payloads
                )
            return len(payloads)

        # Use the procedure result as the employee source, including for the
        # append path. No employee table name or column identifier is required.
        employees = self._fetch_company_employees(company_code)
        employee = self._find_employee(employees, login_id)
        if employee is None or not self._employee_is_active(employee):
            raise DatabaseEmployeeNotFound("EMPLOYEE_NOT_FOUND")

        vectors = new_vectors
        if not replace:
            existing_blob = self._employee_embedding(employee)
            if existing_blob:
                existing = self._validated_matrix(
                    self._deserialize_embeddings(existing_blob)
                )
                vectors = np.ascontiguousarray(
                    np.vstack((existing, new_vectors)), dtype=np.float32
                )

        connection = self._connect_sqlserver()
        try:
            cursor = connection.cursor()
            cursor.execute(
                "EXEC dbo.proc_UpdateFaceultyFacePunch1 ?, ?, ?",
                login_id,
                company_code,
                pyodbc.Binary(vectors.tobytes()),
            )
            connection.commit()
            return len(vectors)
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def has_face_embedding(self, login_id: str, company_code: str) -> bool:
        """Check enrollment status using the company's stored procedure."""
        if self.mode == "sqlite":
            return self.employee_exists(login_id, company_code)

        with closing(self._connect_sqlserver()) as connection:
            row = connection.cursor().execute(
                "EXEC dbo.proc_HasFaceEmbedding ?, ?", login_id, company_code
            ).fetchone()
        return bool(row[0]) if row is not None else False

    def get_all_active_embeddings(
        self, company_code: str | None = None
    ) -> list[np.ndarray]:
        """
        Read all active company enrollments.

        SQL Server requires company_code because proc_GetUserCredentialFace is
        company-scoped. If omitted, DB_COMPANY_CODE may be configured in config.py.
        """
        if self.mode == "sqlite":
            with self.Session() as session:
                blobs = session.scalars(
                    select(FaceEmbeddingRow.embedding)
                ).all()
        else:
            company_code = company_code or getattr(config, "DB_COMPANY_CODE", None)
            if not company_code:
                raise ValueError(
                    "company_code is required for get_all_active_embeddings() "
                    "when using SQL Server"
                )
            employees = self._fetch_company_employees(company_code)
            blobs = [
                self._employee_embedding(row)
                for row in employees
                if self._employee_is_active(row)
                and self._employee_embedding(row) is not None
            ]

        return [
            vector
            for blob in blobs
            if blob is not None and len(blob) > 0
            for vector in self._deserialize_embeddings(blob)
        ]

    def save_registration_embeddings(
        self,
        login_id: str,
        company_code: str,
        embeddings: list[np.ndarray],
        matches: Callable,
    ) -> int:
        """Create-only enrollment with duplicate-face validation.

        SQL Server reads employees through proc_GetUserCredentialFace. An
        application lock serializes this service's registration transactions.
        """
        vectors = self._validated_matrix(embeddings)

        if self.mode == "sqlite":
            with self.engine.connect() as connection:
                connection.exec_driver_sql("BEGIN IMMEDIATE")
                try:
                    with self.Session(bind=connection) as session:
                        rows = session.scalars(select(FaceEmbeddingRow)).all()

                        if any(row.login_id == login_id for row in rows):
                            raise RegistrationDenied("ALREADY_REGISTERED")

                        stored = [
                            vector
                            for row in rows
                            for vector in self._deserialize_embeddings(row.embedding)
                        ]
                        if any(matches(vector, stored) for vector in vectors):
                            raise RegistrationDenied("FACE_ALREADY_REGISTERED")

                        now = datetime.now(timezone.utc)
                        session.add_all(
                            FaceEmbeddingRow(
                                login_id=login_id,
                                embedding=self._to_bytes(vector),
                                model=config.MODEL_NAME,
                                created_at=now,
                            )
                            for vector in vectors
                        )
                        session.flush()
                    connection.commit()
                except Exception:
                    connection.rollback()
                    raise
            return len(vectors)

        connection = self._connect_sqlserver()
        try:
            cursor = connection.cursor()

            # The lock is transaction-owned and therefore released on commit
            # or rollback. All service instances must use this same resource name.
            cursor.execute("BEGIN TRANSACTION")
            lock_row = cursor.execute(
                """
                DECLARE @lock_result INT;
                EXEC @lock_result = sys.sp_getapplock
                    @Resource = 'FaceEnrollment',
                    @LockMode = 'Exclusive',
                    @LockOwner = 'Transaction',
                    @LockTimeout = 15000;
                SELECT @lock_result;
                """
            ).fetchone()
            if lock_row is None or lock_row[0] < 0:
                raise RuntimeError("Could not acquire enrollment lock")

            employees = self._fetch_company_employees(company_code, connection)
            target = self._find_employee(employees, login_id)

            if target is None or not self._employee_is_active(target):
                raise DatabaseEmployeeNotFound("EMPLOYEE_NOT_FOUND")

            target_embedding = self._employee_embedding(target)
            if target_embedding is not None and len(target_embedding) > 0:
                raise RegistrationDenied("ALREADY_REGISTERED")

            stored = [
                vector
                for row in employees
                if self._employee_is_active(row)
                for blob in [self._employee_embedding(row)]
                if blob is not None and len(blob) > 0
                for vector in self._deserialize_embeddings(blob)
            ]
            if any(matches(vector, stored) for vector in vectors):
                raise RegistrationDenied("FACE_ALREADY_REGISTERED")

            cursor.execute(
                "EXEC dbo.proc_UpdateFacultyFacePunch ?, ?, ?",
                login_id,
                company_code,
                pyodbc.Binary(vectors.tobytes()),
            )
            connection.commit()
            return len(vectors)

        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def employee_exists(self, login_id: str, company_code: str) -> bool:
        if self.mode == "sqlite":
            with self.Session() as session:
                return (
                    session.scalar(
                        select(FaceEmbeddingRow.id)
                        .where(FaceEmbeddingRow.login_id == login_id)
                        .limit(1)
                    )
                    is not None
                )

        employees = self._fetch_company_employees(company_code)
        employee = self._find_employee(employees, login_id)
        return employee is not None and self._employee_is_active(employee)

    def health_check(self) -> bool:
        try:
            if self.mode == "sqlite":
                with self.engine.connect() as connection:
                    connection.exec_driver_sql("SELECT 1")
            else:
                with closing(self._connect_sqlserver()) as connection:
                    connection.cursor().execute("SELECT 1").fetchone()
            return True
        except Exception as exc:
            logger.warning(
                "database_health_failed mode=%s error=%s",
                self.mode,
                type(exc).__name__,
            )
            return False
