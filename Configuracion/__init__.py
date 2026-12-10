"""Lee config.json; las credenciales permanecen en secrets/.env."""
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter

BASE = Path(__file__).resolve().parent.parent
with (Path(__file__).resolve().parent / 'config.json').open(encoding='utf-8') as archivo:
    CONFIG = json.load(archivo)

load_dotenv(BASE / 'secrets' / '.env')
URL_A = CONFIG['agentes']['agente_a']['url']
URL_B = CONFIG['agentes']['agente_b']['url']


def modelo():
    return ChatOpenRouter(
        api_key=os.environ['OPENROUTER_API_KEY'],
        model=CONFIG['llm']['model']
    )
