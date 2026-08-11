import os

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
DEV_USER_ID = os.getenv("DEV_USER_ID", "user-1")

API_TIMEOUT = int(os.getenv("API_TIMEOUT", "30"))
LLM_API_TIMEOUT = int(os.getenv("LLM_API_TIMEOUT", "120"))
