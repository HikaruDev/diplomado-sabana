import os
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain_core.load import dumpd

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / "secrets" / ".env")

llm = ChatOpenRouter(
    api_key=os.environ["OPENROUTER_API_KEY"],
    model=os.environ["LLM_MODEL"]  # Asegúrate de usar un modelo con soporte para Tools y sin saturación
)

async def main():
    # TODO el ciclo de vida del agente debe ocurrir DENTRO del async with
    async with MCPAdapter(BASE / "ToolsMcp.py") as operaciones:
        herramientas = await operaciones.list_tools()

        print("Herramientas disponibles:")
        print([h.name for h in herramientas])

        system_agent = """
        Eres un agente que dispone de herramientas externas.
        Para responder cada solicitud, selecciona la herramienta
        más adecuada según su nombre y descripción.
        Utiliza los resultados de las herramientas para responder.
        """

        agente = create_agent(
            model=llm,
            tools=herramientas,
            system_prompt=system_agent
        )

        usuario = input("\nUsuario: ").strip()

        resultado = await agente.ainvoke(
            {"messages": [{"role": "user", "content": usuario}]},
            config={"recursion_limit": 10}
        )

        print(json.dumps(dumpd(resultado), indent=2, ensure_ascii=False))

        # Imprime solo el mensaje final del asistente de forma limpia
        print("\nRespuesta:", resultado["messages"][-1].content)

if __name__ == "__main__":
    asyncio.run(main())
