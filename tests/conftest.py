import os

# state_manager initializes a singleton at import time. Keep it off the bot's
# database even when a developer has a real DB_PATH in the environment or .env.
os.environ["DB_PATH"] = ":memory:"
