

import pyodbc

# Connection string
conn = pyodbc.connect(
    "Driver={ODBC Driver 17 for SQL Server};"
    "Server=localhost,1433;"   # or your server name
    "Database=YourDB;"
    "Trusted_Connection=yes;"  # or use UID/PWD
)

cursor = conn.cursor()

# Run query
cursor.execute("SELECT TOP 5 * FROM Employees")

# Fetch results
for row in cursor.fetchall():
    print(row)

conn.close()

