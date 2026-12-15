from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from Agente_B.Especialistas.Calendario import calendario
from Agente_B.Especialistas.Correo import correo
from Configuracion import modelo


# 1. Estado compartido por los nodos del grafo.
class Estado(TypedDict):
    prompt_usuario: str
    especializado: str
    respuesta: str


# 2. Instrucciones del orquestador B.
METAPROMPT = """Eres el orquestador del Agente B. Analiza la solicitud y clasifícala en uno de los dos especialistas disponibles:

- CORREO: Para leer, buscar, resumir, redactar correos electrónicos, crear borradores o enviar mensajes por Gmail.
- CALENDARIO: Para consultar eventos, verificar disponibilidad/espacios libres o agendar reuniones en Google Calendar.

Reglas estrictas:
1. Analiza la acción principal solicitada (si incluye contexto previo como texto o resultados de documentos, úsalo solo para entender qué acción de correo o calendario se pide).
2. Responde ÚNICAMENTE con una de las dos etiquetas exactas: CORREO o CALENDARIO. Sin puntos, sin explicaciones ni texto adicional."""

OPCIONES_VALIDAS = {"CORREO", "CALENDARIO"}


async def orquestador(estado: Estado):
    respuesta_llm = await modelo().ainvoke(
        [
            SystemMessage(content=METAPROMPT),
            HumanMessage(content=estado["prompt_usuario"]),
        ]
    )

    contenido = respuesta_llm.content
    if not isinstance(contenido, str):
        contenido = " ".join(
            b.get("text", "")
            for b in contenido
            if isinstance(b, dict) and b.get("type") == "text"
        )

    etiqueta = contenido.strip().upper().replace(".", "")
    if etiqueta not in OPCIONES_VALIDAS:
        raise ValueError(
            f"Especialista no válido devuelto por el orquestador B: '{etiqueta}'"
        )

    return {"especializado": etiqueta}


def _enrutar(estado: Estado) -> str:
    return estado["especializado"]


def crear_grafo(sesion_correo, sesion_calendario):
    grafo = StateGraph(Estado)

    async def nodo_correo(estado: Estado):
        resultado = await correo(estado["prompt_usuario"], sesion_correo)
        return {"respuesta": resultado}

    async def nodo_calendario(estado: Estado):
        resultado = await calendario(estado["prompt_usuario"], sesion_calendario)
        return {"respuesta": resultado}

    grafo.add_node("Orquestador", orquestador)
    grafo.add_node("CORREO", nodo_correo)
    grafo.add_node("CALENDARIO", nodo_calendario)

    grafo.add_edge(START, "Orquestador")

    grafo.add_conditional_edges(
        "Orquestador", _enrutar, {"CORREO": "CORREO", "CALENDARIO": "CALENDARIO"}
    )

    grafo.add_edge("CORREO", END)
    grafo.add_edge("CALENDARIO", END)

    return grafo.compile()


if __name__ == "__main__":
    from A2A.Protocolo import servir
    from Composio_Services.Conexion import conectar
    from Configuracion import URL_B

    sesion_correo = conectar("gmail")
    sesion_calendario = conectar("googlecalendar")

    try:
        habilidades = [
            (
                "correo",
                "Gestión de Correo",
                "Lee, redacta, crea borradores y envía correos electrónicos en Gmail.",
            ),
            (
                "calendario",
                "Gestión de Agenda",
                "Consulta eventos, busca disponibilidad y agenda reuniones en Google Calendar.",
            ),
        ]
        grafo_compilado = crear_grafo(sesion_correo, sesion_calendario)
        servir(
            grafo=grafo_compilado,
            nombre="Agente B - Operaciones Externas",
            descripcion="Agente especializado en Gmail y Google Calendar mediante Composio MCP.",
            url=URL_B,
            habilidades=habilidades,
        )
    finally:
        sesion_correo.delete()
        sesion_calendario.delete()
