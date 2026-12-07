import pyodbc
import numpy as np

# =========================
# SQL Server connection
# =========================
connection_string = (
    "DRIVER={ODBC Driver 17 for SQL Server};"
    "SERVER=172.23.1.66;"
    "DATABASE=Flyhigh_Roy;"
    "Trusted_Connection=yes;"
)

# =========================
# TEST EMBEDDING
# Replace this with a real embedding later
# =========================
embedding = np.random.randn(512).astype(np.float32)

# normalize it like InsightFace normed_embedding
embedding = embedding / np.linalg.norm(embedding)

print("Original shape:", embedding.shape)
print("Original dtype:", embedding.dtype)

# Convert vector -> raw bytes
embedding_bytes = embedding.tobytes()

print("Bytes:", len(embedding_bytes))
# Should be 2048

# =========================
# Test employee
# =========================
LOGIN_ID = "TEST_FACE_001"
EMPLOYEE_NAME = "Face Test User"

conn = pyodbc.connect(
    connection_string,
    timeout=10
)

cursor = conn.cursor()

# =========================
# Remove previous test row
# =========================
cursor.execute(
    """
    DELETE FROM m_userCreadential
    WHERE LoginId = ?
    """,
    LOGIN_ID
)

# =========================
# Insert embedding
# =========================
cursor.execute(
    """
    INSERT INTO m_userCreadential
    (
        LoginId,
        Employee_Name,
        Face_Embedding,
        Created_At,
        Active
    )
    VALUES (?, ?, ?, GETDATE(), 1)
    """,
    LOGIN_ID,
    EMPLOYEE_NAME,
    pyodbc.Binary(embedding_bytes)
)

conn.commit()

print("\nINSERT SUCCESSFUL")

# =========================
# Read it back
# =========================
cursor.execute(
    """
    SELECT
        Id,
        LoginId,
        Employee_Name,
        Face_Embedding,
        Active
    FROM m_userCreadential
    WHERE LoginId = ?
    """,
    LOGIN_ID
)

row = cursor.fetchone()

if row is None:
    print("ERROR: Row not found")
else:
    print("\nROW FOUND")
    print("ID:", row.Id)
    print("LoginId:", row.LoginId)
    print("Name:", row.Employee_Name)
    print("Active:", row.Active)

    raw_bytes = bytes(row.Face_Embedding)

    print("Stored bytes:", len(raw_bytes))

    restored_embedding = np.frombuffer(
        raw_bytes,
        dtype=np.float32
    )

    print("\nRestored shape:", restored_embedding.shape)
    print("Restored dtype:", restored_embedding.dtype)

    # Check if identical
    print(
        "Same as original:",
        np.allclose(
            embedding,
            restored_embedding
        )
    )

conn.close()