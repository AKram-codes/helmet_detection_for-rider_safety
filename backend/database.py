import hashlib
import os
from datetime import datetime

import mysql.connector
from dotenv import load_dotenv
from mysql.connector import Error
from mysql.connector.errors import IntegrityError


class DatabaseManager:
    def __init__(self, env_path=None):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.env_path = env_path or os.path.join(base_dir, "backend", ".env")

        load_dotenv(self.env_path)
        self.db_host = os.getenv("DB_HOST", "localhost")
        self.db_user = os.getenv("DB_USER", "root")
        self.db_password = os.getenv("DB_PASSWORD", "root")
        self.db_name = os.getenv("DB_NAME", "helmet_detection")

        self.connection = None
        self._initialize_database()

    def _connect_server(self):
        return mysql.connector.connect(
            host=self.db_host,
            user=self.db_user,
            password=self.db_password
        )

    def _connect_database(self):
        return mysql.connector.connect(
            host=self.db_host,
            user=self.db_user,
            password=self.db_password,
            database=self.db_name
        )

    def _initialize_database(self):
        server_conn = None
        server_cursor = None
        db_cursor = None
        try:
            server_conn = self._connect_server()
            server_cursor = server_conn.cursor()
            server_cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{self.db_name}`")
            server_conn.commit()
        except Error as exc:
            raise RuntimeError(f"Database server initialization failed: {exc}") from exc
        finally:
            if server_cursor:
                server_cursor.close()
            if server_conn:
                server_conn.close()

        try:
            self.connection = self._connect_database()
            db_cursor = self.connection.cursor()
            db_cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    username VARCHAR(100) UNIQUE NOT NULL,
                    password_hash VARCHAR(64) NOT NULL,
                    full_name VARCHAR(150),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self.connection.commit()
            self._ensure_default_admin_user()
        except Error as exc:
            raise RuntimeError(f"Database schema initialization failed: {exc}") from exc
        finally:
            if db_cursor:
                db_cursor.close()

    def _ensure_connection(self):
        if self.connection is None:
            self.connection = self._connect_database()
            return
        self.connection.ping(reconnect=True, attempts=2, delay=1)

    @staticmethod
    def _hash_password(password):
        return hashlib.sha256(password.encode("utf-8")).hexdigest()

    def _ensure_default_admin_user(self):
        cursor = self.connection.cursor()
        try:
            cursor.execute("SELECT id FROM users WHERE username = %s", ("admin",))
            existing = cursor.fetchone()
            if existing:
                return

            cursor.execute(
                "INSERT INTO users (username, password_hash, full_name) VALUES (%s, %s, %s)",
                ("admin", self._hash_password("1234"), "Administrator")
            )
            self.connection.commit()
        finally:
            cursor.close()

    def register_user(self, username, password, full_name=""):
        self._ensure_connection()
        cursor = self.connection.cursor()
        try:
            cursor.execute(
                "INSERT INTO users (username, password_hash, full_name) VALUES (%s, %s, %s)",
                (username, self._hash_password(password), full_name)
            )
            self.connection.commit()
            return True, "User registered successfully."
        except IntegrityError:
            return False, "Username already exists."
        except Error as exc:
            return False, f"Registration failed: {exc}"
        finally:
            cursor.close()

    def authenticate_user(self, username, password):
        self._ensure_connection()
        cursor = self.connection.cursor(dictionary=True)
        try:
            cursor.execute(
                """
                SELECT id, username, full_name, created_at
                FROM users
                WHERE username = %s AND password_hash = %s
                """,
                (username, self._hash_password(password))
            )
            return cursor.fetchone()
        finally:
            cursor.close()

    def get_user_by_username(self, username):
        self._ensure_connection()
        cursor = self.connection.cursor(dictionary=True)
        try:
            cursor.execute(
                """
                SELECT id, username, full_name, created_at
                FROM users
                WHERE username = %s
                """,
                (username,)
            )
            return cursor.fetchone()
        finally:
            cursor.close()

    def close(self):
        if self.connection:
            self.connection.close()
