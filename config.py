# config.py
from dotenv import load_dotenv
import os

# Charge les variables du fichier .env
load_dotenv()

# Clé API Groq
GROQ_API_KEY = os.getenv("GROQ_API_KEY")