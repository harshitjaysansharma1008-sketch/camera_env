"""Database adapter for SQLite development and the company SQL Server.

PUBLIC INTERFACE — keep stable: initialize, get_embeddings, save_embeddings,
employee_exists, and health_check. SQL Server details must stay in this file.
Only raw normalized float32 embeddings are stored; webcam images are never stored.
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import logging
import re

import numpy as np
import pyodbc
from sqlalchemy import Column, DateTime, Integer, LargeBinary, String, create_engine, delete, select
from sqlalchemy.orm import declarative_base, sessionmaker

import config

logger = logging.getLogger("face-service.database")
Base = declarative_base()


class DatabaseEmployeeNotFound(LookupError):
    """The company owns employee rows, so this service must not insert a missing one."""


class RegistrationDenied(ValueError):
    """Registration must not replace an enrollment or enroll a duplicate person."""



class FaceEmbeddingRow(Base):
    """INTERNAL: SQLite-only development schema (one row per embedding)."""
    __tablename__ = "face_embeddings"
    id = Column(Integer, primary_key=True)
    login_id = Column(String(128), nullable=False, index=True)
    embedding = Column(LargeBinary, nullable=False)
    model = Column(String(64), nullable=False, default=config.MODEL_NAME)
    created_at = Column(DateTime(timezone=True), nullable=False)


def _quoted_identifier(value: str) -> str:
    """Validate configured SQL identifiers; query values still use ? parameters."""
    parts = value.split(".")
    if not parts or any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", part) for part in parts):
        raise ValueError(f"Invalid configured SQL identifier: {value!r}")
    return ".".join(f"[{part}]" for part in parts)


class Database:
    def __init__(self, url: str | None = None):
        # Passing a URL explicitly preserves the existing isolated SQLite test API.
        self.mode = "sqlite" if url is not None else config.DB_MODE.lower()
        self.engine = None
        self.Session = None
        if self.mode == "sqlite":
            sqlite_url = url or config.DB_URL
            kwargs = {"connect_args": {"check_same_thread": False}} if sqlite_url.startswith("sqlite") else {"pool_pre_ping": True}
            self.engine = create_engine(sqlite_url, **kwargs)
            self.Session = sessionmaker(bind=self.engine, expire_on_commit=False)
        elif self.mode == "sqlserver":
            self.table = _quoted_identifier(config.DB_TABLE)
            self.login_column = _quoted_identifier(config.DB_LOGIN_ID_COLUMN)
            self.embedding_column = _quoted_identifier(config.DB_EMBEDDING_COLUMN)
            self.active_column = _quoted_identifier(config.DB_ACTIVE_COLUMN)
            self.company_code = _quoted_identifier(config.DB_COMPANY_CODE_COLUMN)
            self.created_column = _quoted_identifier(config.DB_CREATED_AT_COLUMN)
        else:
            raise ValueError("DB_MODE must be 'sqlite' or 'sqlserver'")

    @property
    def requires_existing_employee(self) -> bool:
        return self.mode == "sqlserver"

    def _connect_sqlserver(self):
        """Create a fresh connection per operation; cursors are never shared across threads."""
        trusted = "yes" if config.DB_TRUSTED_CONNECTION else "no"
        connection_string = (
            f"DRIVER={{{config.DB_DRIVER}}};SERVER={config.DB_SERVER};"
            f"DATABASE={config.DB_NAME};Trusted_Connection={trusted};"
        )
        return pyodbc.connect(connection_string, timeout=config.DB_CONNECTION_TIMEOUT)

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
                raise ValueError("Every embedding must be finite float32 with shape (512,)")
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
        return [np.asarray(row, dtype=np.float32).copy() for row in matrix]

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

    def get_embeddings(self, login_id: str, company_code: str) -> list[np.ndarray]:
        if self.mode == "sqlite":
            with self.Session() as session:
                rows = session.scalars(select(FaceEmbeddingRow).where(FaceEmbeddingRow.login_id == login_id)).all()
                return [self._from_bytes(row.embedding) for row in rows]

        sql = f"""
            SELECT {self.embedding_column}
            FROM {self.table}
            WHERE {self.login_column} = ?
            AND {self.company_code} = ?
            AND {self.active_column} = 1
            """
        with closing(self._connect_sqlserver()) as connection:
            row = connection.cursor().execute(sql, login_id, company_code).fetchone()
        if row is None or row[0] is None:
            return []
        try:
            return self._deserialize_embeddings(row[0])
        except (TypeError, ValueError):
            logger.error("malformed_embedding login_id=%s", login_id)
            return []

    def save_embeddings(self, login_id: str, company_code: str, embeddings: list[np.ndarray], replace: bool = True) -> int:
        if self.mode == "sqlite":
            payloads = [self._to_bytes(item) for item in embeddings]
            with self.Session.begin() as session:
                if replace:
                    session.execute(delete(FaceEmbeddingRow).where(FaceEmbeddingRow.login_id == login_id))
                now = datetime.now(timezone.utc)
                session.add_all(FaceEmbeddingRow(login_id=login_id, embedding=p, model=config.MODEL_NAME, created_at=now) for p in payloads)
            return len(payloads)

        new_vectors = self._validated_matrix(embeddings)
        select_sql = f"SELECT {self.embedding_column} FROM {self.table} WHERE {self.login_column} = ? AND {self.company_code} = ? AND {self.active_column} = 1"
        update_sql = f"UPDATE {self.table} SET {self.embedding_column} = ?, {self.created_column} = GETDATE() WHERE {self.login_column} = ? AND {self.company_code} = ? AND {self.active_column} = 1"
        connection = self._connect_sqlserver()
        try:
            cursor = connection.cursor()
            existing = cursor.execute(select_sql, login_id, company_code).fetchone()
            if existing is None:
                raise DatabaseEmployeeNotFound("EMPLOYEE_NOT_FOUND")
            vectors = new_vectors
            if not replace and existing[0] is not None:
                old_vectors = self._validated_matrix(self._deserialize_embeddings(existing[0]))
                vectors = np.ascontiguousarray(np.vstack((old_vectors, new_vectors)), dtype=np.float32)
            cursor.execute(update_sql, pyodbc.Binary(vectors.tobytes()), login_id,company_code)
            if cursor.rowcount != 1:
                raise DatabaseEmployeeNotFound("EMPLOYEE_NOT_FOUND")
            connection.commit()
            return len(vectors)
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def has_face_embedding(self, login_id: str, company_code: str) -> bool:
        """Nonempty data is protected even if the stored blob is malformed."""
        if self.mode == "sqlite":
            return self.employee_exists(login_id, company_code)
        sql = f"SELECT TOP (1) 1 FROM {self.table} WHERE {self.login_column} = ? AND {self.company_code} = ? AND {self.active_column} = 1 AND DATALENGTH({self.embedding_column}) > 0"
        with closing(self._connect_sqlserver()) as connection:
            return connection.cursor().execute(sql, login_id, company_code).fetchone() is not None


    def get_all_active_embeddings(self) -> list[np.ndarray]:
        """Read every vector in every active enrollment; malformed data fails closed."""
        if self.mode == "sqlite":
            with self.Session() as session:
                blobs = session.scalars(select(FaceEmbeddingRow.embedding)).all()
        else:
            sql = f"SELECT {self.embedding_column} FROM {self.table} WHERE {self.active_column} = 1 AND DATALENGTH({self.embedding_column}) > 0"
            with closing(self._connect_sqlserver()) as connection:
                blobs = [row[0] for row in connection.cursor().execute(sql).fetchall()]
        return [vector for blob in blobs for vector in self._deserialize_embeddings(blob)]


    def save_registration_embeddings(self, login_id: str, company_code: str, embeddings: list[np.ndarray], matches) -> int:
        """Create-only enrollment, with duplicate revalidation in the write transaction.

        matches uses the caller's existing face comparison policy. The SQL Server
        table lock serializes enrollments across LoginIds and service processes.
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
                        stored = [vector for row in rows for vector in self._deserialize_embeddings(row.embedding)]
                        if any(matches(vector, stored) for vector in vectors):
                            raise RegistrationDenied("FACE_ALREADY_REGISTERED")
                        now = datetime.now(timezone.utc)
                        session.add_all(FaceEmbeddingRow(login_id=login_id, embedding=self._to_bytes(vector), model=config.MODEL_NAME, created_at=now) for vector in vectors)
                        session.flush()
                    connection.commit()
                except Exception:
                    connection.rollback()
                    raise
            return len(vectors)

        connection = self._connect_sqlserver()
        try:
            cursor = connection.cursor()
            # Acquire the exclusive lock before inspecting either target or peers.
            target_sql = f"SELECT {self.embedding_column}, {self.active_column} FROM {self.table} WITH (TABLOCKX, HOLDLOCK) WHERE {self.login_column} = ? AND {self.company_code} = ? AND {self.active_column} = 1"
            targets = cursor.execute(target_sql, login_id, company_code).fetchall()
            if not targets or not any(row[1] == 1 for row in targets):
                raise DatabaseEmployeeNotFound("EMPLOYEE_NOT_FOUND")
            if any(row[0] is not None and len(row[0]) > 0 for row in targets):
                raise RegistrationDenied("ALREADY_REGISTERED")
            enrolled_sql = f"SELECT {self.embedding_column} FROM {self.table} WHERE {self.active_column} = 1 AND DATALENGTH({self.embedding_column}) > 0"
            stored = [vector for row in cursor.execute(enrolled_sql).fetchall() for vector in self._deserialize_embeddings(row[0])]
            if any(matches(vector, stored) for vector in vectors):
                raise RegistrationDenied("FACE_ALREADY_REGISTERED")
            update_sql = f"UPDATE {self.table} SET {self.embedding_column} = ?, {self.created_column} = GETDATE() WHERE {self.login_column} = ? AND {self.company_code} = ? AND {self.active_column} = 1 AND ({self.embedding_column} IS NULL OR DATALENGTH({self.embedding_column}) = 0)"
            cursor.execute(update_sql, pyodbc.Binary(vectors.tobytes()), login_id, company_code)
            if cursor.rowcount != 1:
                raise RegistrationDenied("ALREADY_REGISTERED")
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
                return session.scalar(select(FaceEmbeddingRow.id).where(FaceEmbeddingRow.login_id == login_id).limit(1)) is not None
        sql = f"SELECT TOP (1) 1 FROM {self.table} WHERE {self.login_column} = ? AND {self.company_code} = ? AND {self.active_column} = 1"
        with closing(self._connect_sqlserver()) as connection:
            return connection.cursor().execute(sql, login_id,company_code).fetchone() is not None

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
            logger.warning("database_health_failed mode=%s error=%s", self.mode, type(exc).__name__)
            return False
