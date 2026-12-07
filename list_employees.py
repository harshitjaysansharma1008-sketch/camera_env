import pyodbc

connection_string = (
    "DRIVER={ODBC Driver 17 for SQL Server};"
    "SERVER=172.23.1.66;"
    "DATABASE=Flyhigh_Roy;"
    "Trusted_Connection=yes;"
)

conn = pyodbc.connect(connection_string, timeout=10)
cursor = conn.cursor()

cursor.execute(
    """
    SELECT Employee_Name, LoginId
    FROM m_userCreadential
    ORDER BY Employee_Name
    """
)

rows = cursor.fetchall()

print(f"\nTotal employees: {len(rows)}\n")
print("-" * 60)

for row in rows:
    print(f"Name:     {row.Employee_Name}")
    print(f"Login ID: {row.LoginId}")
    print("-" * 60)

conn.close()