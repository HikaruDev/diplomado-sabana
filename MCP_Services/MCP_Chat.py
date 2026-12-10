import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.messages import SystemMessage, HumanMessage
from mcp.server import MCPServer

BASE = Path(__file__).resolve().parent.parent
load_dotenv(BASE / 'secrets' / '.env')
llm = ChatOpenRouter(api_key=os.environ['OPENROUTER_API_KEY'], model=os.environ['LLM_MODEL'])
mcp = MCPServer('Chat')


@mcp.tool()
def consultar_chat(pregunta: str) -> str:
    """Responde preguntas generales y definiciones breves."""
    # TODO: preparar SystemMessage y HumanMessage, llamar llm.invoke y devolver el contenido.
    raise NotImplementedError('Completar consultar_chat.')


@mcp.tool()
def chat_thinking(pregunta: str) -> str:
    """Analiza problemas complejos con la estrategia Plan-and-Solve."""
    # TODO: analizar objetivo y restricciones, proponer un plan y redactar la respuesta.
    # TODO: realizar las tres llamadas consecutivas con llm.invoke().
    raise NotImplementedError('Completar chat_thinking.')


if __name__ == '__main__':
    mcp.run(transport='stdio')
