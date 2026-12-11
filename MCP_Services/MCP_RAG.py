import os
import json
from pathlib import Path
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from mcp.server import MCPServer

BASE = Path(__file__).resolve().parent.parent
load_dotenv(BASE / 'secrets' / '.env')
with (BASE / 'Configuracion' / 'config.json').open(encoding='utf-8') as archivo:
    CONFIG = json.load(archivo)
llm = ChatOpenRouter(api_key=os.environ['OPENROUTER_API_KEY'], model=CONFIG['llm']['model'])
rag = CONFIG['rag']
embeddings = HuggingFaceEmbeddings(model_name=rag['modelo_embeddings'])
base_vectorial = Chroma(collection_name=rag['coleccion'], embedding_function=embeddings,
                        persist_directory=str(BASE / rag['ruta_base_vectorial']))
mcp = MCPServer('RAG')


def indexar():
    # TODO: cargar rag['ruta_documento'], dividir con chunk_size y chunk_overlap.
    # TODO: generar IDs estables y guardar los fragmentos en base_vectorial.
    loader = PyPDFLoader(str(BASE / rag['ruta_documento']))
    documentos = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=rag['chunk_size'],
        chunk_overlap=rag['chunk_overlap']
    )
    fragmentos = splitter.split_documents(documentos)
    
    if not fragmentos:
        raise ValueError('El PDF no contiene texto.')

    ids = [f"{rag['coleccion']}_{i}" for i in range(len(fragmentos))]

    base_vectorial.add_documents(documents=fragmentos, ids=ids)
    #raise NotImplementedError('Completar indexación RAG.')


@mcp.tool()
def consultar_rag(pregunta: str) -> str:
    """Busca información en los documentos y responde con sus fuentes."""
    # 1. Recuperar fragmentos usando rag['k']
    documentos = base_vectorial.similarity_search(pregunta, k=rag['k'])

    if not documentos:
        return "No se encontró evidencia documental para responder la pregunta."

    # 2. Construir contexto con page_content y metadatos disponibles
    fragmentos_con_fuente = []
    for doc in documentos:
        fuente = doc.metadata.get('source', 'Desconocida')
        pagina = doc.metadata.get('page', 'N/A')
        fragmentos_con_fuente.append(
            f"[Fuente: {fuente}, Página: {pagina}]\n{doc.page_content}"
        )
    contexto = "\n\n".join(fragmentos_con_fuente)

    # 3. Instruir al modelo para responder solo con evidencia y citar fuentes
    instrucciones = (
        "Responde únicamente basándote en la evidencia documental proporcionada en el contexto. "
        "Cita las fuentes (archivo y página) utilizadas en tu respuesta. "
        "Si el contexto no contiene información suficiente para responder, indica claramente que no hay evidencia."
    )

    respuesta = llm.invoke([
        ("system", instrucciones),
        ("human", f"Contexto:\n{contexto}\n\nPregunta: {pregunta}")
    ])

    return respuesta.content
    #raise NotImplementedError('Completar consultar_rag.')


if __name__ == '__main__':
    import sys
    if '--indexar' in sys.argv:
        indexar()
    else:
        mcp.run(transport='stdio')
