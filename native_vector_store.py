# pip install openai

from pathlib import Path
from openai import OpenAI
import os
os.environ["OPENAI_API_KEY"] = {open ai api key}

client = OpenAI()

CARPETA_DOCS = Path("docs")   # mete aquí tus .txt, .pdf, .md, etc.
PREGUNTA = "¿What is the IA Act?"

def crear_vector_store(nombre: str = "openai_vector_01"):
    """Fase 1: crear el índice vectorial."""
    return client.vector_stores.create(name=nombre)

def subir_documentos(vector_store_id: str, carpeta: Path):
    """Fase 2: subir archivos y esperar a que queden listos."""
    if not carpeta.exists():
        raise FileNotFoundError(f"No existe la carpeta: {carpeta}")

    archivos_subidos = []
    for ruta in carpeta.iterdir():
        if ruta.is_file():
            with ruta.open("rb") as f:
                # upload_and_poll sube el archivo y espera a que termine el procesamiento
                client.vector_stores.files.upload_and_poll(
                    vector_store_id=vector_store_id,
                    file=f
                )
            archivos_subidos.append(ruta.name)

    return archivos_subidos

def buscar_fragmentos(vector_store_id: str, pregunta: str, top_k: int = 3):
    """Fase 3: recuperar los fragmentos más relevantes."""
    resultados = client.vector_stores.search(
        vector_store_id=vector_store_id,
        query=pregunta,
    )

    fragmentos = []
    for item in resultados.data[:top_k]:
        texto = "\n".join(
            parte.text for parte in item.content if parte.type == "text"
        )
        fragmentos.append(
            {
                "file": item.filename,
                "score": item.score,
                "text": texto,
            }
        )

    return fragmentos

def construir_contexto(fragmentos):
    """Fase 4A: unir los fragmentos recuperados en un contexto corto."""
    bloques = []
    for f in fragmentos:
        bloques.append(
            f"Archivo: {f['file']} | score: {f['score']:.3f}\n{f['text']}"
        )
    return "\n\n---\n\n".join(bloques)

def responder_con_contexto(pregunta: str, contexto: str):
    """Fase 4B: pedir al modelo que responda usando solo el contexto recuperado."""
    prompt = f"""
Eres un asistente RAG.
Responde solo con base en el contexto.
Si el contexto no alcanza, dilo claramente.

PREGUNTA:
{pregunta}

CONTEXTO:
{contexto}
""".strip()

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=prompt,
    )

    return response.output_text

def main():
    # 1) Crear vector store
    vs = crear_vector_store("openai_vector_01")
    print(f"Vector store creado: {vs.id}")

    # 2) Subir documentos
    archivos = subir_documentos(vs.id, CARPETA_DOCS)
    print(f"Archivos subidos: {archivos}")

    # 3) Buscar información relevante
    fragmentos = buscar_fragmentos(vs.id, PREGUNTA, top_k=3)

    print("\nFragmentos recuperados:")
    for f in fragmentos:
        print(f"\n- {f['file']} (score={f['score']:.3f})")
        print(f["text"][:500])

    # 4) Generar respuesta final
    contexto = construir_contexto(fragmentos)
    respuesta = responder_con_contexto(PREGUNTA, contexto)

    print("\nRespuesta final:")
    print(respuesta)

if __name__ == "__main__":
    main()
