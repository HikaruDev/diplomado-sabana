import asyncio

from A2A.Cliente import consultar_agente
from Configuracion import URL_A


async def main():
    print("Cliente A2A conectado al Agente A. Escribe 'salir' para terminar.\n")
    while True:
        solicitud = input("Usuario: ").strip()
        if solicitud.lower() in {"salir", "exit", "quit"}:
            break
        if not solicitud:
            continue

        respuesta = await consultar_agente(URL_A, solicitud)
        print(f"\nAgente A:\n{respuesta}\n")


if __name__ == "__main__":
    asyncio.run(main())
