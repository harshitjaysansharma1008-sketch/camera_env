import pyodbc
import socket
import traceback
from datetime import datetime

# ============================================================
# DATABASE CONFIGURATION
# ============================================================

SERVER = "NEW_SERVER_IP"
PORT = 1433
DATABASE = "NEW_DATABASE_NAME"

USERNAME = "YOUR_SQL_LOGIN"
PASSWORD = "YOUR_SQL_PASSWORD"

DRIVER = "ODBC Driver 17 for SQL Server"

TABLE = "m_userCreadential"

# ============================================================
# DEBUGGING HELPERS
# ============================================================

def section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def check_network():
    section("1. NETWORK CONNECTIVITY TEST")

    print(f"Server : {SERVER}")
    print(f"Port   : {PORT}")

    try:
        sock = socket.create_connection((SERVER, PORT), timeout=5)
        print("[SUCCESS] TCP connection established!")
        sock.close()
        return True

    except Exception as e:
        print("[FAILED] Cannot reach SQL Server port.")
        print(type(e).__name__, ":", e)
        return False


def check_driver():
    section("2. ODBC DRIVER CHECK")

    drivers = pyodbc.drivers()

    print("Installed ODBC drivers:")

    for driver in drivers:
        print(" -", driver)

    if DRIVER in drivers:
        print(f"\n[SUCCESS] {DRIVER} is installed.")
        return True

    print(f"\n[FAILED] {DRIVER} is NOT installed.")
    return False


# ============================================================
# MAIN DATABASE TEST
# ============================================================

def test_database():

    section("DATABASE CONNECTION DIAGNOSTICS")

    print("Time:", datetime.now())
    print("Server:", SERVER)
    print("Database:", DATABASE)
    print("Username:", USERNAME)
    print("Authentication: SQL Server Authentication")

    check_network()
    check_driver()

    # --------------------------------------------------------
    # CONNECTION STRING
    # --------------------------------------------------------

    connection_string = (
        f"DRIVER={{{DRIVER}}};"
        f"SERVER=tcp:{SERVER},{PORT};"
        f"DATABASE={DATABASE};"
        f"UID={USERNAME};"
        f"PWD={PASSWORD};"
        "Encrypt=yes;"
        "TrustServerCertificate=no;"
        "Connection Timeout=10;"
    )

    conn = None

    try:

        section("3. SQL SERVER AUTHENTICATION")

        print("Attempting SQL Server login...")

        conn = pyodbc.connect(
            connection_string,
            timeout=10
        )

        print("[SUCCESS] DATABASE CONNECTION ESTABLISHED!")

        cursor = conn.cursor()

        # ----------------------------------------------------
        # SERVER INFORMATION
        # ----------------------------------------------------

        section("4. SERVER INFORMATION")

        cursor.execute("""
            SELECT
                @@SERVERNAME AS ServerName,
                DB_NAME() AS DatabaseName,
                SYSTEM_USER AS SystemUser,
                ORIGINAL_LOGIN() AS OriginalLogin,
                SUSER_SNAME() AS LoginName,
                HOST_NAME() AS ClientHost,
                APP_NAME() AS ApplicationName,
                GETDATE() AS ServerTime
        """)

        row = cursor.fetchone()

        print("Server Name      :", row.ServerName)
        print("Database         :", row.DatabaseName)
        print("System User      :", row.SystemUser)
        print("Original Login   :", row.OriginalLogin)
        print("Login Name       :", row.LoginName)
        print("Client Host      :", row.ClientHost)
        print("Application      :", row.ApplicationName)
        print("SQL Server Time  :", row.ServerTime)

        # ----------------------------------------------------
        # DATABASE PERMISSIONS
        # ----------------------------------------------------

        section("5. DATABASE PERMISSIONS")

        cursor.execute("""
            SELECT
                HAS_PERMS_BY_NAME(DB_NAME(), 'DATABASE', 'CONNECT')
                    AS CanConnect,
                HAS_PERMS_BY_NAME(DB_NAME(), 'DATABASE', 'SELECT')
                    AS CanSelect,
                HAS_PERMS_BY_NAME(DB_NAME(), 'DATABASE', 'EXECUTE')
                    AS CanExecute
        """)

        row = cursor.fetchone()

        print("CONNECT permission :", row.CanConnect)
        print("SELECT permission  :", row.CanSelect)
        print("EXECUTE permission :", row.CanExecute)

        # ----------------------------------------------------
        # TABLE INFORMATION
        # ----------------------------------------------------

        section("6. TABLE EXISTENCE")

        cursor.execute("""
            SELECT
                TABLE_SCHEMA,
                TABLE_NAME
            FROM INFORMATION_SCHEMA.TABLES
            WHERE TABLE_NAME = ?
        """, TABLE)

        tables = cursor.fetchall()

        if not tables:
            print("[FAILED] Table not found or not visible!")
        else:
            for table in tables:
                print("[FOUND] Schema:", table.TABLE_SCHEMA)
                print("[FOUND] Table :", table.TABLE_NAME)

        # ----------------------------------------------------
        # COLUMN INFORMATION
        # ----------------------------------------------------

        section("7. TABLE COLUMN STRUCTURE")

        cursor.execute("""
            SELECT
                COLUMN_NAME,
                DATA_TYPE,
                CHARACTER_MAXIMUM_LENGTH,
                IS_NULLABLE
            FROM INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_NAME = ?
            ORDER BY ORDINAL_POSITION
        """, TABLE)

        columns = cursor.fetchall()

        if not columns:
            print("[WARNING] No visible columns found.")
        else:
            for col in columns:
                print(
                    f"{col.COLUMN_NAME:25} "
                    f"Type={col.DATA_TYPE:15} "
                    f"Length={col.CHARACTER_MAXIMUM_LENGTH} "
                    f"Nullable={col.IS_NULLABLE}"
                )

        # ----------------------------------------------------
        # SAMPLE RECORDS
        # ----------------------------------------------------

        section("8. SAMPLE EMPLOYEE RECORDS")

        try:

            cursor.execute("""
                SELECT TOP 5
                    Id,
                    LoginId,
                    Employee_Name,
                    DATALENGTH(Face_Embedding) AS EmbeddingBytes,
                    Created_At,
                    Active
                FROM dbo.m_userCreadential
            """)

            rows = cursor.fetchall()

            print("Rows returned:", len(rows))

            for row in rows:
                print(
                    "ID:", row.Id,
                    "| Login:", row.LoginId,
                    "| Name:", row.Employee_Name,
                    "| Embedding Bytes:", row.EmbeddingBytes,
                    "| Created:", row.Created_At,
                    "| Active:", row.Active
                )

        except Exception as e:
            print("[FAILED] Table query failed.")
            print(type(e).__name__, ":", e)

        # ----------------------------------------------------
        # STORED PROCEDURES
        # ----------------------------------------------------

        section("9. STORED PROCEDURE AVAILABILITY")

        procedures = [
            "proc_GetUserCredential",
            "proc_UpdateDetails",
            "proc_HasFaceEmbedding"
        ]

        for procedure in procedures:

            cursor.execute("""
                SELECT
                    SCHEMA_NAME(schema_id),
                    name
                FROM sys.procedures
                WHERE name = ?
            """, procedure)

            result = cursor.fetchone()

            if result:
                print(f"[FOUND] {result[0]}.{result[1]}")
            else:
                print(f"[NOT FOUND] {procedure}")

        # ----------------------------------------------------
        # FINAL CHECK
        # ----------------------------------------------------

        section("10. FINAL CONNECTION TEST")

        cursor.execute("SELECT 1")

        print("[SUCCESS] SQL Server responded to SELECT 1.")
        print("[SUCCESS] Database connection is operational.")

    except Exception as e:

        section("DATABASE CONNECTION / QUERY FAILED")

        print("Exception Type:", type(e).__name__)
        print("Error Message:", str(e))

        print("\nFULL ERROR TRACEBACK:")
        traceback.print_exc()

        if hasattr(e, "args"):
            print("\nODBC ERROR DETAILS:")
            for arg in e.args:
                print(arg)

    finally:

        if conn:
            conn.close()
            print("\nDatabase connection closed.")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    test_database()