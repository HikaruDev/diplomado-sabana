from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from Configuracion import BASE, modelo


async def chat(solicitud):
    async with MCPAdapter(BASE / 'MCP_Services' / 'MCP_Chat.py') as conexion:
        herramientas = await conexion.list_tools()
        # TODO: definir el metaprompt para elegir Chat normal o Thinking.
        # TODO: crear el agente y ejecutarlo con ainvoke.
        # TODO: mostrar los nombres de las herramientas y devolver la respuesta.
        raise NotImplementedError('Completar chat.')
