import pyodbc

LOGIN_ID = "TEST_FACE_0012"
EMPLOYEE_NAME = "umesh sir"

connection_string = (
    "DRIVER={ODBC Driver 17 for SQL Server};"
    "SERVER=172.23.1.66;"
    "DATABASE=Flyhigh_Roy;"
    "Trusted_Connection=yes;"
)

conn = pyodbc.connect(connection_string, timeout=10)
cursor = conn.cursor()

# Check whether it already exists
cursor.execute(
    """
    SELECT Id, LoginId, Employee_Name, Active
    FROM m_userCreadential
    WHERE LoginId = ?
    """,
    LOGIN_ID
)

row = cursor.fetchone()

if row:
    print("ROW ALREADY EXISTS")
    print(row)

else:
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
        VALUES (?, ?, NULL, GETDATE(), 1)
        """,
        LOGIN_ID,
        EMPLOYEE_NAME
    )

    conn.commit()

    print("ROW CREATED SUCCESSFULLY")
    print("LoginId:", LOGIN_ID)
    print("Name:", EMPLOYEE_NAME)

conn.close()