from mcp.server.fastmcp import FastMCP
from langchain_community.utilities import SQLDatabase
from sqlalchemy import inspect
from dotenv import load_dotenv
import ast
from sqlalchemy import text
from geoalchemy2 import Geometry
import os
import httpx
import json

load_dotenv()

mcp = FastMCP("postgis-server")

def _get_db() -> SQLDatabase:
    host = os.getenv("POSTGRES_HOST")
    port = os.getenv("POSTGRES_PORT")
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")
    database = os.getenv("POSTGRES_DATABASE")
    uri = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{database}"
    return SQLDatabase.from_uri(uri)


def _build_schema(db: SQLDatabase, schema: str = "public") -> str:
    engine = getattr(db, "_engine", None)
    out = []

    try:
        if engine:
            insp = inspect(engine)
            try:
                tables = insp.get_table_names(schema=schema)
            except Exception:
                tables = insp.get_table_names()

            # Collecter toutes les FK pour la section relations
            all_fks = []

            for table in tables:
                out.append(f"Table {table}:")

                try:
                    cols = insp.get_columns(table, schema=schema)
                except Exception:
                    cols = insp.get_columns(table)

                try:
                    pk = insp.get_pk_constraint(table, schema=schema)
                    pk_cols = set(pk.get("constrained_columns", []))
                except Exception:
                    pk_cols = set()

                try:
                    fks = insp.get_foreign_keys(table, schema=schema)
                except Exception:
                    fks = []

                fk_map = {}
                for fk in fks:
                    for local_col, ref_col in zip(fk["constrained_columns"], fk["referred_columns"]):
                        ref_table = fk["referred_table"]
                        fk_map[local_col] = (ref_table, ref_col)
                        all_fks.append((table, local_col, ref_table, ref_col))

                for c in cols:
                    name = c.get("name")
                    col_type = c.get("type")
                    flags = []
                    if name in pk_cols:
                        flags.append("PK")
                    if name in fk_map:
                        ref_table, ref_col = fk_map[name]
                        flags.append(f"FK -> {ref_table}.{ref_col}")
                    flag_str = f" [{', '.join(flags)}]" if flags else ""
                    out.append(f"  - {name}: {col_type}{flag_str}")

                # Commentaires de colonnes (PostgreSQL)
                try:
                    with engine.connect() as conn:
                        result = conn.execute(
                            text(
                                "SELECT column_name, col_description("
                                "  (SELECT oid FROM pg_class WHERE relname = :table), "
                                "  ordinal_position"
                                ") as comment "
                                "FROM information_schema.columns "
                                "WHERE table_schema = :schema AND table_name = :table "
                                "ORDER BY ordinal_position"
                            ),
                            {"table": table, "schema": schema},
                        )
                        for row in result:
                            if row[1]:
                                out.append(f"    # {row[0]}: {row[1]}")
                except Exception:
                    pass

                out.append("")

            # Section relations explicites
            if all_fks:
                out.append("Relations (jointures possibles):")
                for local_table, local_col, ref_table, ref_col in all_fks:
                    out.append(f"  - {local_table}.{local_col} = {ref_table}.{ref_col}")
                out.append("")

        else:
            out.append(db.get_table_info() or "")
    except Exception:
        out.append(db.get_table_info() or "")

    # Geometry columns
    try:
        raw = db.run(
            "SELECT f_table_name AS table, f_geometry_column AS column, type, srid "
            "FROM public.geometry_columns;"
        )
        rows = ast.literal_eval(raw) if isinstance(raw, str) else raw
        if rows:
            out.append("Geometry columns:")
            for r in rows:
                if isinstance(r, (list, tuple)) and len(r) >= 4:
                    out.append(f"  - {r[0]}.{r[1]}: {r[2]} SRID={r[3]}")
    except Exception:
        pass

    return "\n".join(out).strip()
@mcp.tool()
def get_schema() -> str:
    """Retourne le schéma complet de la base PostGIS."""
    db = _get_db()
    return _build_schema(db)


@mcp.tool()
def run_sql(query: str) -> str:
    """Execute une requete SQL et retourne le resultat en string."""
    db = _get_db()
    query = query.replace("```sql", "").replace("```", "").strip()
    try:
        result = db.run(query)
        return result if result and result != "[]" else "Aucun résultat retourné."
    except Exception as e:
        return f"ERREUR: {e}"


@mcp.tool()
def run_geojson_sql(query: str) -> str:
    """Execute une requete SQL qui retourne du GeoJSON (colonne 'geojson')."""
    db = _get_db()
    query = query.replace("```sql", "").replace("```", "").strip()
    try:
        result = db.run(query)
        return str(result)
    except Exception as e:
        return f"ERREUR: {e}"


def _ollama_call(system: str, user: str) -> str:
    model = os.getenv("MISTRAL_MODEL", "mistral")
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    response = httpx.post(f"{host}/api/chat", json=payload, timeout=60)
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


@mcp.tool()
def translate(text: str, direction: str = "fr_to_en") -> str:
    """Traduit un texte entre le francais et l'anglais.
    direction: 'fr_to_en' (francais -> anglais) ou 'en_to_fr' (anglais -> francais).
    """
    from deep_translator import GoogleTranslator
    src, tgt = ("fr", "en") if direction == "fr_to_en" else ("en", "fr")
    return GoogleTranslator(source=src, target=tgt).translate(text)


@mcp.tool()
def rewrite_for_sql(question: str, schema_summary: str = "") -> str:
    """Reformule une question utilisateur en langage clair et non ambigu
    pour faciliter la generation d'une requete SQL precise.
    schema_summary: extrait optionnel du schema pour aider la reformulation.
    """
    context = f"\nDatabase schema excerpt:\n{schema_summary}" if schema_summary else ""
    system = (
    "You are a data analyst expert in SQL and PostGIS databases."
    " Rewrite the user question into a clear, unambiguous, complete English specification"
    " that a SQL query generator can use directly."
    " Be explicit about: tables involved, filters, aggregations, joins, ordering, and limits."
    " Do NOT write any SQL code, only plain English."
    f"{context}"
)
    return _ollama_call(system, question)


if __name__ == "__main__":
    mcp.run(transport="stdio")