from app.database import engine

try:
    connection = engine.connect()
    print("✅ Kết nối SQL Server thành công!")
    connection.close()
except Exception as e:
    print("❌ Lỗi kết nối:", e)