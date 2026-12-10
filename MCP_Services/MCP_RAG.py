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
    raise NotImplementedError('Completar indexación RAG.')


@mcp.tool()
def consultar_rag(pregunta: str) -> str:
    """Busca información en los documentos y responde con sus fuentes."""
    # TODO: recuperar rag['k'] fragmentos con similarity_search().
    # TODO: construir contexto con las fuentes y consultar el modelo.
    raise NotImplementedError('Completar consultar_rag.')


if __name__ == '__main__':
    import sys
    if '--indexar' in sys.argv:
        indexar()
    else:
        mcp.run(transport='stdio')
