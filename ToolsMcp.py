from mcp.server import MCPServer
mcp = MCPServer("Ejemplo")

@mcp.tool()
def saludar(nombre: str) -> str:
    """Genera un saludo cordial personalizado para el usuario.
    
    Args:
        nombre: El nombre de la persona a saludar.
    """
    return f"¡Hola, {nombre.strip()}!"

@mcp.tool()
def contar_palabras(texto: str) -> int:
    """Cuenta la cantidad exacta de palabras en un texto dado.
    Útil cuando el usuario pide saber la longitud o número de palabras de un párrafo o documento.
    
    Args:
        texto: La cadena de texto que se desea analizar.
    """
    if not texto.strip():
        return 0
    return len(texto.split())

@mcp.tool()
def estilo_bizantino(texto: str) -> str:
    """Instruye al modelo para reescribir un texto con estilo bizantino.
    
    Args:
        texto: El texto original a transformar.
    """
    return f"Reescribe el siguiente texto en estilo bizantino (solemne, complejo y con rodeos): '{texto}'"

if __name__ == "__main__":
    mcp.run(transport="stdio")