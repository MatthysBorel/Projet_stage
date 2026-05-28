from __future__ import annotations

import ast
import asyncio
import base64
import io
import re
import json
import os
from datetime import datetime
import folium
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image
from streamlit_folium import st_folium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

load_dotenv()
MCP_SERVER_SCRIPT = os.path.join(os.path.dirname(__file__), "mcp_server.py")
NOW = datetime.now()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

def _llm(temperature: float = 0) -> ChatOllama:
    return ChatOllama(model=OLLAMA_MODEL, temperature=temperature)


async def _call_mcp(tool: str, args: dict) -> str:
    params = StdioServerParameters(command="python", args=[MCP_SERVER_SCRIPT])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool, args)
            return result.content[0].text if result.content else ""


def mcp_call(tool: str, args: dict) -> str:
    return asyncio.run(_call_mcp(tool, args))


def get_schema() -> str:
    if "schema_cache" not in st.session_state:
        st.session_state.schema_cache = mcp_call("get_schema", {})
    return st.session_state.schema_cache


def route_query(question: str, chat_history: list) -> str:
    q = question.lower()

    map_keywords = ["carte", "map", "géographique", "localisation", "coordonnées", "affiche"]
    image_keywords = ["graphique", "graph", "histogramme", "courbe", "visualise", "chart", "plot", "diagramme"]

    if any(k in q for k in map_keywords):
        return "map"
    if any(k in q for k in image_keywords):
        return "image"

    schema = get_schema()
    prompt = (
        f"You are a data analyst and database specialist.\n"
        f"Schema: {schema[:500]}\n"
        f"History: {chat_history}\n"
        f"Question: {question}\n"
        "Answer ONLY with 'sql', 'image' or 'map'."
    )
    response = _llm().invoke(prompt)
    return response.content.strip().lower().split()[0]


def generate_sql(question: str, chat_history: list) -> str:
    schema = get_schema()
    prompt = f"""You are a data analyst working for a company.
You are interacting with a user who asks questions about the company's spatial database (PostGIS).
From the table schema below, write a SQL query that would answer the user's question.
Also take into account the conversation history when formulating your response.

If the question concerns time, the current date is: {NOW}.

The database tracks life trajectories broken down into life episodes.
There are 4 episode types: family, professional, leisure and residential.
An episode has a start and an end marked by an event, and episodes are chained:
the end of one episode is the start of the next.

RULES:
- Return ONLY the SQL query, no backticks, no explanation
- NEVER use ST_DistanceSphere(), use ST_Distance(geom::geography, geom::geography)
- To cast text to int: CAST(NULLIF(regexp_replace(col, '\\D', '', 'g'), '') AS INTEGER)
- To count rows, ALWAYS use COUNT(*), never COUNT(column_name)
- 'NA' is a literal city value stored in the database (string "NA"). Never treat it as NULL, NaN, or a missing value. If the user mentions "NA", use WHERE commune = 'NA' or equivalent.

<SCHEMA>{schema}</SCHEMA>

Use the exact column names from the schema, not from the examples.
Conversation history: {chat_history}

Before writing the SQL query, you must:
1. Identify the tables containing the requested data
2. Identify the joins needed to link these tables
3. Write the query only after these two steps

If the question mentions "family episodes", use the familial_episode table. Never substitute a table for a simpler one.
Write only the SQL query — no explanatory text, no comments, no backticks.

Examples:
Question: What are the successive places of residence of person 5067, in chronological order?
SQL:
SELECT r.type_episode, l.commune, r.date_debut, r.date_fin
FROM residential_episode r
JOIN localisation l ON r.fk_ref_loc = l.pk_ref_loc
WHERE r.fk_personne_id = 5067
ORDER BY r.date_debut;

Question: Top 10 cities with the most residential episodes?
SQL:
SELECT l.commune, COUNT(*) AS nb_episodes
FROM residential_episode r
JOIN localisation l ON r.fk_ref_loc = l.pk_ref_loc
GROUP BY l.commune
ORDER BY nb_episodes DESC
LIMIT 10;

Question: Which persons have lived in more than 3 different cities?
SQL:
WITH residential_count AS (
    SELECT r.fk_personne_id, COUNT(DISTINCT l.commune) AS nb_communes
    FROM residential_episode r
    JOIN localisation l ON r.fk_ref_loc = l.pk_ref_loc
    GROUP BY r.fk_personne_id
)
SELECT rc.fk_personne_id, rc.nb_communes
FROM residential_count rc
WHERE rc.nb_communes > 3;

Question: Which professional episodes took place within 50 km of the persons' birthplace? (limit 20)
SQL:
SELECT
pe.pk_professionnal_episode,
pe.type_episode,
pe.date_debut,
pe.date_fin,
p.pk_personne_id,
l_ep.commune AS lieu_episode,
l_birth.commune AS lieu_naissance,
ST_Distance(
    l_ep.geom::geography,
    l_birth.geom::geography
) / 1000 AS distance_km
FROM professionnal_episode pe
JOIN personne p ON pe.fk_personne_id = p.pk_personne_id
JOIN localisation l_ep ON pe.fk_ref_loc = l_ep.pk_ref_loc
JOIN localisation l_birth ON p.fk_ref_loc = l_birth.pk_ref_loc
WHERE ST_Distance(
    l_ep.geom::geography,
    l_birth.geom::geography
) < 50000
ORDER BY distance_km
LIMIT 20;

History: {chat_history}
Question: {question}
SQL:"""
    response = _llm().invoke(prompt)
    return response.content.replace("```sql", "").replace("```", "").strip()


def generate_answer(question: str, sql: str, sql_result: str, chat_history: list) -> str:
    prompt = f"""You are a data analyst. Answer the question based EXCLUSIVELY on the SQL result provided.

ABSOLUTE RULES:
- Do NOT invent any data.
- If the SQL result is empty or contains an error, say so explicitly.
- Your answer must cite the exact values present in the result.
- Do not give approximate or generic values like "[city]" or "[number]".
- Write your final answer in French.

Question: {question}

SQL result (source of truth):
{sql_result}

Answer in French citing the exact values from the result. End with the SQL query used:
```sql
{sql}
```"""
    response = _llm().invoke(prompt)
    return response.content


def generate_geojson_sql(question: str, chat_history: list, error: str = None) -> str:
    schema = get_schema()
    error_block = f"\nPrevious error: {error}\nFix it." if error else ""

    prompt = f"""You are a PostGIS SQL expert.
Generate ONLY a complete SQL query that returns a GeoJSON FeatureCollection.
No backticks, no explanation.

CRITICAL TABLE MAPPING — respect this exactly, never substitute one table for another:
- residential episodes   -> table: residential_episode,    fk column: fk_ref_loc
- professional episodes  -> table: professionnal_episode,  fk column: fk_ref_loc
- family episodes        -> table: familial_episode,       fk column: fk_ref_loc
- leisure episodes       -> table: loisir_episode,         fk column: fk_ref_loc

RULES:
- the geom column is ONLY in the localisation table (alias l), never in the episode table.
- 'NA' is a literal city string, never NULL.
- Never reuse aliases already used.
- Never use window functions (ROW_NUMBER, RANK, etc.) directly inside json_build_object or json_agg.
- Always compute window functions in a CTE or subquery first.
- If no specific person is mentioned, do NOT filter by person id — return all matching episodes.

Schema:
{schema}

Example — map of ALL professional episodes:
SELECT json_build_object(
    'type', 'FeatureCollection',
    'features', json_agg(
        json_build_object(
            'type', 'Feature',
            'geometry', ST_AsGeoJSON(l.geom)::json,
            'properties', json_build_object(
                'commune', l.commune,
                'date_debut', pe.date_debut,
                'date_fin', pe.date_fin,
                'fk_personne_id', pe.fk_personne_id
            )
        )
    )
) AS geojson
FROM professionnal_episode pe
JOIN localisation l ON pe.fk_ref_loc = l.pk_ref_loc;

Example — map of residential episodes for person 5067:
SELECT json_build_object(
    'type', 'FeatureCollection',
    'features', json_agg(
        json_build_object(
            'type', 'Feature',
            'geometry', ST_AsGeoJSON(l.geom)::json,
            'properties', json_build_object(
                'commune', l.commune,
                'date_debut', r.date_debut,
                'date_fin', r.date_fin
            )
        )
    )
) AS geojson
FROM residential_episode r
JOIN localisation l ON r.fk_ref_loc = l.pk_ref_loc
WHERE r.fk_personne_id = 5067;

History: {chat_history}
Question: {question}{error_block}
SQL:"""

    response = _llm().invoke(prompt)
    sql = response.content.replace("```sql", "").replace("```", "").strip()
    sql = re.sub(r'\br\.geom\b', 'l.geom', sql)
    return sql


def run_graph(question: str) -> str:
    import pandas as pd
    from langchain_community.utilities import SQLDatabase

    host = os.getenv("POSTGRES_HOST")
    port = os.getenv("POSTGRES_PORT")
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")
    database = os.getenv("POSTGRES_DATABASE")

    if not all([host, port, user, password, database]):
        raise ValueError(f"Missing environment variables: HOST={host} PORT={port} USER={user} DB={database}")

    db_uri = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{database}"
    db = SQLDatabase.from_uri(db_uri)

    sql = generate_sql(question, [])
    sql = sql.replace("```sql", "").replace("```", "").strip()

    df = pd.read_sql(sql, db._engine)
    df = df.fillna("NA") if df.isnull().values.any() else df

    if df.empty:
        raise ValueError("The SQL query returned no data.")

    columns_info = ", ".join([f"{col} ({df[col].dtype})" for col in df.columns])
    sample = df.head(5).to_string(index=False)

    full_prompt = f"""Generate only Python code using matplotlib.
THE CODE MUST BE IMMEDIATELY EXECUTABLE.
No text, no Markdown, no ``` tags allowed.
NEVER call plt.savefig(), plt.show() or plt.close().
Do not import anything (pandas, matplotlib, io are already available).

The DataFrame is called df and is ALREADY LOADED. Do not reload it.
Available columns: {columns_info}
Data sample:
{sample}

Use only the columns listed above.
Generate a chart suited to the data to answer the question.
plt.figure(figsize=(10, 6)) must be the first line.
End with plt.tight_layout().

Question: {question}
Python code:"""

    response = _llm().invoke(full_prompt)
    code = response.content.replace("```python", "").replace("```", "").strip()

    plt.close("all")
    exec(code, {"plt": plt, "pd": pd, "df": df})
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close("all")
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def generate_titre(question: str) -> str:
    prompt = f"Generate a short and concise French title for a map or chart based on: {question}\nTitle:"
    return _llm().invoke(prompt).content.strip()


if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        AIMessage(content="Bonjour ! Je suis un assistant SQL. Demandez-moi ce que vous voulez sur votre base de données.")
    ]
if "maps_data" not in st.session_state:
    st.session_state.maps_data = {}
if "db_connected" not in st.session_state:
    st.session_state.db_connected = False

st.set_page_config(page_title="Chat avec ta BDD (Ollama + MCP)", page_icon="🗄️")
st.title("Chat avec ta base de données")

with st.sidebar:
    st.subheader("Parametres")
    st.write(f"Modele Ollama: `{OLLAMA_MODEL}`")
    if st.button("Connecter et charger le schema"):
        with st.spinner("Chargement du schema..."):
            schema = get_schema()
            st.session_state.db_connected = True
            st.success("Connecte!")
            st.markdown(schema)
    if st.session_state.db_connected:
        st.success("Base connectee")


def _choose_tooltip_fields(geojson: dict, max_fields: int = 2) -> list:
    features = geojson.get("features") or []
    if not features:
        return []
    props = features[0].get("properties", {}) or {}
    prefer = ["name", "label", "type_episode", "commune", "pk_residential_episode", "id"]
    for p in prefer:
        if p in props:
            return [p]
    return [k for k in props if k.lower() not in ("geom", "geometry")][:max_fields]


def parse_geojson_result(result: str) -> dict:
    result = result.strip()
    if result.startswith("[") or result.startswith("("):
        parsed = ast.literal_eval(result)
        if isinstance(parsed, list) and parsed:
            item = parsed[0]
            return item[0] if isinstance(item, tuple) else item
        return parsed
    return json.loads(result)


def render_message(message):
    raw = message.content
    content = raw[0] if isinstance(raw, list) and raw and isinstance(raw[0], dict) else raw

    if isinstance(message, AIMessage):
        with st.chat_message("AI"):
            if isinstance(content, str) and content.startswith("data:image/png;base64,"):
                image_data = content.split(",")[1]
                image = Image.open(io.BytesIO(base64.b64decode(image_data)))
                st.image(image)
            elif isinstance(content, dict) and content.get("type") == "stored_map":
                map_id = content.get("map_id")
                if map_id in st.session_state.maps_data:
                    d = st.session_state.maps_data[map_id]
                    m = folium.Map(location=[46.603354, 1.888334], zoom_start=6)
                    fields = _choose_tooltip_fields(d["geojson"])
                    gj = folium.GeoJson(d["geojson"], name="geojson")
                    if fields:
                        gj.add_child(folium.GeoJsonTooltip(fields=fields, aliases=[f"{f}:" for f in fields]))
                    gj.add_to(m)
                    st_folium(m, width=700, height=500, key=f"map_{map_id}")
                    st.markdown(f"### {d['titre']}")
            else:
                st.markdown(content)
    elif isinstance(message, HumanMessage):
        with st.chat_message("Human"):
            st.markdown(message.content)


for msg in st.session_state.chat_history:
    render_message(msg)

user_query = st.chat_input("Ecrivez un message...")
if user_query and user_query.strip():
    if not st.session_state.db_connected:
        st.warning("Connectez-vous d'abord via le panneau lateral.")
        st.stop()

    st.session_state.chat_history.append(HumanMessage(content=user_query))
    with st.chat_message("Human"):
        st.markdown(user_query)

    with st.chat_message("AI"):
        route = route_query(user_query, st.session_state.chat_history)
        response = None

        if "image" in route:
            with st.spinner("Generation du graphique..."):
                try:
                    rewritten = mcp_call("rewrite_for_sql", {"question": user_query, "schema_summary": get_schema()[:800]})

                    img_b64 = run_graph(rewritten)
                    image_data = img_b64.split(",")[1]
                    st.image(Image.open(io.BytesIO(base64.b64decode(image_data))))
                    response = img_b64
                except Exception as e:
                    response = f"Erreur lors de la génération du graphique : {e}"
                    st.error(response)

        elif "map" in route:
            with st.spinner("Generation de la carte..."):
                try:
                    titre = generate_titre(user_query)
                    rewritten = mcp_call("rewrite_for_sql", {"question": user_query, "schema_summary": get_schema()[:800]})
                    geo_sql = generate_geojson_sql(rewritten, st.session_state.chat_history)

                    with st.expander("Requete SQL GeoJSON"):
                        st.code(geo_sql, language="sql")

                    raw_result = mcp_call("run_geojson_sql", {"query": geo_sql})

                    with st.expander("Resultat brut"):
                        st.write(raw_result[:500])

                    geojson_data = parse_geojson_result(raw_result)

                    m = folium.Map(location=[46.603354, 1.888334], zoom_start=6)
                    fields = _choose_tooltip_fields(geojson_data)
                    gj = folium.GeoJson(geojson_data, name="geojson")
                    if fields:
                        gj.add_child(folium.GeoJsonTooltip(fields=fields, aliases=[f"{f}:" for f in fields]))
                    gj.add_to(m)
                    st_folium(m, width=700, height=500)
                    st.markdown(f"### {titre}")

                    map_id = len(st.session_state.chat_history) + 1
                    st.session_state.maps_data[map_id] = {"geojson": geojson_data, "titre": titre}
                    response = {"type": "stored_map", "map_id": map_id, "titre": titre}
                except Exception as e:
                    import traceback
                    response = f"Erreur lors de la génération de la carte : {e}"
                    st.error(response)
                    with st.expander("Detail"):
                        st.code(traceback.format_exc())

        else:
            with st.spinner("Generation de la reponse SQL..."):
                try:
                    rewritten = mcp_call("rewrite_for_sql", {"question": user_query, "schema_summary": get_schema()[:800]})

                    with st.expander("Clarification"):
                        st.write(rewritten)

                    sql = generate_sql(rewritten, st.session_state.chat_history)

                    with st.expander("Requete SQL generee"):
                        st.code(sql, language="sql")

                    sql_result = mcp_call("run_sql", {"query": sql})

                    with st.expander("Resultat brut MCP"):
                        st.write(sql_result)

                    if not sql_result or sql_result.strip() in ("", "[]", "None"):
                        response = f"La requête n'a retourné aucun résultat.\n\n```sql\n{sql}\n```"
                        st.markdown(response)
                    elif sql_result.startswith("ERREUR"):
                        response = f"Erreur SQL : {sql_result}\n\n```sql\n{sql}\n```"
                        st.error(response)
                    else:
                        response = generate_answer(user_query, sql, sql_result, st.session_state.chat_history)
                        st.markdown(response)
                except Exception as e:
                    response = f"Erreur : {e}"
                    st.error(response)

    if isinstance(response, dict):
        st.session_state.chat_history.append(AIMessage(content=[response]))
    elif response:
        st.session_state.chat_history.append(AIMessage(content=response))