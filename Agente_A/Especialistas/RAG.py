from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from Configuracion import BASE, modelo


async def rag(solicitud):
    async with MCPAdapter(BASE / 'MCP_Services' / 'MCP_RAG.py') as conexion:
        herramientas = [h for h in await conexion.list_tools() if h.name == 'consultar_rag']
        if not herramientas:
            raise RuntimeError('El servidor MCP RAG no publicó consultar_rag.')
        # TODO: Definir el metaprompt del especialista documental.
        # TODO: Crear el agente y ejecutarlo con ainvoke().
        # TODO: Devolver la respuesta obtenida.
        raise NotImplementedError('Completar rag.')
