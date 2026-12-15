import os

from composio import SESSION_PRESET_DIRECT_TOOLS, Composio
from fastmcp.client.transports import StreamableHttpTransport
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter

from Composio_Services.Confirmacion import crear_confirmacion
from Configuracion import modelo

HERRAMIENTAS = {
    "gmail": ["GMAIL_FETCH_EMAILS", "GMAIL_CREATE_EMAIL_DRAFT", "GMAIL_SEND_EMAIL"],
    "googlecalendar": [
        "GOOGLECALENDAR_EVENTS_LIST",
        "GOOGLECALENDAR_FIND_FREE_SLOTS",
        "GOOGLECALENDAR_CREATE_EVENT",
    ],
}


# 1. Crear la sesión y autorizar la cuenta si todavía no está conectada.
def conectar(toolkit):
    composio = Composio(api_key=os.environ["COMPOSIO_API_KEY"])
    sesion = composio.sessions.create(
        user_id=os.environ["COMPOSIO_USER_ID"],
        toolkits=[toolkit],
        tools={toolkit: {"enable": HERRAMIENTAS[toolkit]}},
        session_preset=SESSION_PRESET_DIRECT_TOOLS,
        mcp=True,
    )
    try:
        conectados = [
            t.slug
            for t in sesion.toolkits().items
            if t.connection is not None and t.connection.is_active
        ]
        if toolkit not in conectados:
            autorizacion = sesion.authorize(toolkit)
            print(f"Autoriza {toolkit}: {autorizacion.redirect_url}")
            autorizacion.wait_for_connection(120)
        return sesion
    except Exception:
        sesion.delete()
        raise


# 2. Conectar por MCP, elegir las herramientas y ejecutar el agente.
async def ejecutar(sesion, toolkit, solicitud, system):
    transporte = StreamableHttpTransport(sesion.mcp.url, headers=sesion.mcp.headers)
    async with MCPAdapter(transporte) as externo:
        herramientas = [
            h
            for h in await externo.list_tools()
            if h.name.upper() in HERRAMIENTAS[toolkit]
        ]
        if not herramientas:
            raise RuntimeError(f"No hay herramientas disponibles de {toolkit}.")
        faltantes = set(HERRAMIENTAS[toolkit]) - {h.name.upper() for h in herramientas}
        if faltantes:
            print("Herramientas no disponibles:", ", ".join(sorted(faltantes)))
            system += "\nNo están disponibles: " + ", ".join(sorted(faltantes))

        # La confirmación de escritura está en un archivo independiente.
        confirmar, acciones = crear_confirmacion()
        agente = create_agent(
            model=modelo(),
            tools=herramientas,
            system_prompt=system,
            middleware=[confirmar],
        )
        resultado = await agente.ainvoke(
            {"messages": [{"role": "user", "content": solicitud}]},
            config={"recursion_limit": 10},
        )
        texto = resultado["messages"][-1].content
        if not isinstance(texto, str):
            texto = "\n".join(
                b.get("text", "")
                for b in texto
                if isinstance(b, dict) and b.get("type") == "text"
            )
        if acciones:
            texto += "\n\nResultados de acciones MCP:\n" + "\n".join(acciones)
        return texto
