from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from Configuracion import modelo, URL_B
from A2A.Cliente import consultar_agente
from Agente_A.Especialistas.Chat import chat
from Agente_A.Especialistas.RAG import rag


# 1. Estado compartido por los nodos del grafo.
class Estado(TypedDict):
    prompt_usuario: str
    especializado: str
    respuesta: str


# 2. Instrucciones del orquestador.
METAPROMPT = """
TODO: describir cuándo seleccionar CHAT, RAG, B o END.
TODO: pedir una sola etiqueta, sin explicaciones.
"""


async def orquestador(estado: Estado):
    # TODO: consultar el modelo con la solicitud y resultados anteriores.
    # TODO: validar la respuesta contra CHAT, RAG, B y END.
    raise NotImplementedError('Completar orquestador A.')


async def nodo_chat(estado: Estado):
    # TODO: enviar la solicitud y el contexto previo a chat().
    # TODO: guardar la respuesta en el estado.
    raise NotImplementedError('Completar nodo Chat.')


async def nodo_rag(estado: Estado):
    # TODO: consultar los documentos mediante rag().
    # TODO: guardar la respuesta en el estado.
    raise NotImplementedError('Completar nodo RAG.')


async def nodo_delegar(estado: Estado):
    # TODO: enviar a B una solicitud específica con el contexto necesario.
    # TODO: guardar la respuesta recibida por A2A.
    raise NotImplementedError('Completar delegación A2A.')


def crear_grafo():
    grafo = StateGraph(Estado)
    # TODO: registrar orquestador, CHAT, RAG y B con add_node().
    # TODO: conectar START al orquestador.
    # TODO: agregar las rutas permitidas con add_conditional_edges().
    # TODO: conectar especialistas con el orquestador y finalizar con END.
    # TODO: devolver grafo.compile().
    raise NotImplementedError('Construir y compilar el grafo A.')


if __name__ == '__main__':
    from Configuracion import URL_A
    from A2A.Protocolo import servir
    # TODO: crear el grafo y publicarlo en el servidor A2A de A.
    raise NotImplementedError('Iniciar el servidor A2A del Agente A.')
