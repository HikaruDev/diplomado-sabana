# 1. Imports
from datetime import UTC, datetime
from uuid import UUID, uuid4

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="API de mi agente")


# 2. El contrato: qué entra y qué sale
class ConversationCreate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)


class ConversationRead(BaseModel):
    id: UUID
    title: str | None
    created_at: datetime


# 3. Dónde se guarda: en la memoria del programa
conversaciones: dict[UUID, ConversationRead] = {}


def ahora() -> datetime:
    return datetime.now(UTC)


# 4. Las rutas
@app.get("/v1/health")
def salud() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/conversations", status_code=201)
def crear_conversacion(datos: ConversationCreate) -> ConversationRead:
    conversacion = ConversationRead(
        id=uuid4(),
        title=datos.title,
        created_at=ahora(),
    )
    conversaciones[conversacion.id] = conversacion
    return conversacion


@app.get("/v1/conversations")
def listar_conversaciones() -> list[ConversationRead]:
    return list(conversaciones.values())
