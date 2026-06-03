from mcp.server.fastmcp import FastMCP
from langchain_community.utilities import SQLDatabase
from sqlalchemy import inspect, create_engine, text
from dotenv import load_dotenv
import os
import sys
load_dotenv()

mcp = FastMCP("postgis-server")

def _get_db() -> SQLDatabase:
    host = os.getenv("POSTGRES_HOST")
    port = os.getenv("POSTGRES_PORT")
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")
    database = os.getenv("POSTGRES_DATABASE")
    uri = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{database}"
    return SQLDatabase.from_uri(
        uri,
        engine_args={"connect_args": {"connect_timeout": 10}}
    )

def _get_engine():
    host = os.getenv("POSTGRES_HOST")
    port = os.getenv("POSTGRES_PORT")
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")
    database = os.getenv("POSTGRES_DATABASE")
    uri = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{database}"
    return create_engine(uri, connect_args={"connect_timeout": 10})

def _build_schema(db: SQLDatabase, schema: str = "public") -> str:
    engine = getattr(db, "_engine", None)
    out = []
    geometry_cols = []
    try:
        if engine:
            insp = inspect(engine)
            try:
                tables = insp.get_table_names(schema=schema)
            except Exception:
                tables = insp.get_table_names()
            for table in tables:
                out.append(f"Table {table}:\n")
                try:
                    cols = insp.get_columns(table, schema=schema)
                except Exception:
                    cols = insp.get_columns(table)
                for col in cols:
                    name = col["name"]
                    col_type = str(col["type"])
                    out.append(f"* {name}: {col_type}")
                    if col_type.lower().startswith("geometry"):
                        import re
                        m = re.search(r"geometry\((\w+),(\d+)\)", col_type, re.IGNORECASE)
                        if m:
                            geometry_cols.append((table, name, m.group(1).upper(), m.group(2)))
                out.append("")
        else:
            out.append(db.get_table_info() or "")
            return "\n".join(out)
    except Exception:
        out.append(db.get_table_info() or "")
        return "\n".join(out)
    if geometry_cols:
        out.append("Geometry columns (information from geometry_columns):\n")
        for table, col, geom_type, srid in geometry_cols:
            out.append(f"* {table}.{col}: {geom_type} SRID={srid}")
    return "\n".join(out)

@mcp.tool()
def get_schema() -> str:
    """Retourne le schéma complet de la base PostGIS."""
    db = _get_db()
    return _build_schema(db)

@mcp.tool()
def run_sql(query: str) -> str:
    print("=== RUN_SQL ===")
    """Exécute une requête SQL et retourne le résultat en chaîne de caractères."""
    db = _get_db()
    query = query.replace("```sql", "").replace("```", "").strip()
    try:
        result = db.run(query)
        return result if result and result != "[]" else "Aucun résultat retourné."
    except Exception as e:
        return f"ERREUR: {e}"

@mcp.tool()
def run_geojson_sql(query: str) -> str:
    """Exécute une requête SQL qui retourne du GeoJSON (colonne 'geojson')."""
    db = _get_db()
    query = query.replace("```sql", "").replace("```", "").strip()
    try:
        result = db.run(query)
        return str(result)
    except Exception as e:
        return f"ERREUR: {e}"

@mcp.tool()
def run_graph_sql(query: str) -> str:
    """Exécute une requête SQL et retourne les résultats en JSON pour générer un graphique."""
    import pandas as pd
    print("=== RUN_GRAPH_SQL ===")
    query = query.replace("```sql", "").replace("```", "").strip()
    try:
        engine = _get_engine()
        with engine.connect() as conn:
            from sqlalchemy import text
            result = conn.execute(text(query))
            rows = result.fetchall()
            cols = list(result.keys())
            df = pd.DataFrame(rows, columns=cols)
            df = df.fillna("NA")
            if df.empty:
                return "ERREUR: La requête n'a retourné aucun résultat."
            json_result = df.to_json(orient="records", force_ascii=False)

            print("TAILLE JSON =", len(json_result))
            print(json_result[:500])

            return json_result
    except Exception as e:
        return f"ERREUR: {e}"
    
@mcp.tool()
def translate(text_input: str, direction: str = "fr_to_en") -> str:
    """Traduit un texte entre le français et l'anglais.
    direction : 'fr_to_en' (français -> anglais) ou 'en_to_fr' (anglais -> français).
    """
    from deep_translator import GoogleTranslator
    src, tgt = ("fr", "en") if direction == "fr_to_en" else ("en", "fr")
    return GoogleTranslator(source=src, target=tgt).translate(text_input)

if __name__ == "__main__":
    mcp.run(transport="stdio")