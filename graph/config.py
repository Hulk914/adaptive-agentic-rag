"""Shared environment configuration for model clients."""

import os

from dotenv import load_dotenv

load_dotenv()

CHAT_MODEL = os.getenv("OPENAI_MODEL", "gpt-6.2-sol")
