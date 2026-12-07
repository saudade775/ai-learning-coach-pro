import sqlite3
import os
import datetime
import streamlit as st

# 新建一个 data 文件夹专门放不同用户的数据库
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

def get_connection():
    """核心修改：根据当前用户 ID 连接不同的数据库文件"""
    os.makedirs(DATA_DIR, exist_ok=True)
    uid = st.session_state.get("user_id", "default")
    return sqlite3.connect(os.path.join(DATA_DIR, f"{uid}.db"))

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("CREATE TABLE IF NOT EXISTS profile (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, level TEXT, direction TEXT, time_per_day TEXT, preference TEXT, updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
    cursor.execute("CREATE TABLE IF NOT EXISTS api_config (id INTEGER PRIMARY KEY AUTOINCREMENT, provider TEXT, api_key TEXT, model TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
    cursor.execute("CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT, content TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
    cursor.execute("CREATE TABLE IF NOT EXISTS files (id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT UNIQUE, uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
    cursor.execute("CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY AUTOINCREMENT, content TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
    conn.commit()
    conn.close()

def save_profile(name, level, direction, time_per_day, preference):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM profile")
    cursor.execute("INSERT INTO profile (name, level, direction, time_per_day, preference) VALUES (?, ?, ?, ?, ?)", (name, level, direction, time_per_day, preference))
    conn.commit()
    conn.close()

def load_profile():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name, level, direction, time_per_day, preference FROM profile LIMIT 1")
    row = cursor.fetchone()
    conn.close()
    if row:
        return {"name": row[0] or "", "level": row[1] or "", "direction": row[2] or "", "time_per_day": row[3] or "", "preference": row[4] or ""}
    return {"name": "", "level": "", "direction": "", "time_per_day": "", "preference": ""}

def has_profile():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM profile LIMIT 1")
    row = cursor.fetchone()
    conn.close()
    return row is not None

def save_api_config(provider, api_key, model):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM api_config")
    cursor.execute("INSERT INTO api_config (provider, api_key, model) VALUES (?, ?, ?)", (provider, api_key, model))
    conn.commit()
    conn.close()

def load_api_config():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT provider, api_key, model FROM api_config LIMIT 1")
    row = cursor.fetchone()
    conn.close()
    if row:
        return {"provider": row[0], "api_key": row[1], "model": row[2]}
    return {"provider": "", "api_key": "", "model": ""}

def save_message(role, content):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("INSERT INTO messages (role, content) VALUES (?, ?)", (role, content))
    conn.commit()
    conn.close()

def load_messages():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT role, content FROM messages ORDER BY id ASC")
    rows = cursor.fetchall()
    conn.close()
    return [{"role": r[0], "content": r[1]} for r in rows]

def clear_messages():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM messages")
    conn.commit()
    conn.close()

def save_file(filename):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("INSERT OR IGNORE INTO files(filename) VALUES(?)", (filename,))
    conn.commit()
    conn.close()

def load_files():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT filename FROM files ORDER BY id ASC")
    rows = cursor.fetchall()
    conn.close()
    return [r[0] for r in rows]

def delete_file(filename):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM files WHERE filename = ?", (filename,))
    conn.commit()
    conn.close()

def save_memory(content):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("INSERT INTO memories(content) VALUES(?)", (content,))
    conn.commit()
    conn.close()

def load_memories(limit=10):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT content FROM memories ORDER BY id DESC LIMIT ?", (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [r[0] for r in rows]

def count_messages_last_7_days():
    conn = get_connection()
    cursor = conn.cursor()
    seven_days_ago = (datetime.datetime.now() - datetime.timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute("SELECT COUNT(*) FROM messages WHERE role = 'user' AND created_at >= ?", (seven_days_ago,))
    count = cursor.fetchone()[0]
    conn.close()
    return count

def count_files_last_7_days():
    conn = get_connection()
    cursor = conn.cursor()
    seven_days_ago = (datetime.datetime.now() - datetime.timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute("SELECT COUNT(*) FROM files WHERE uploaded_at >= ?", (seven_days_ago,))
    count = cursor.fetchone()[0]
    conn.close()
    return count

def count_study_days():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT DATE(created_at) FROM messages WHERE role = 'user' ORDER BY DATE(created_at) DESC")
    rows = cursor.fetchall()
    conn.close()
    if not rows: return 0
    dates = [r[0] for r in rows]
    count = 0
    today = datetime.datetime.now().date()
    for i, d in enumerate(dates):
        if str(d) == str(today - datetime.timedelta(days=i)):
            count += 1
        else: break
    return count
