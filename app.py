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
        f"Tu es un analyste de données et spécialiste en bases de données.\n"
        f"Schéma : {schema[:500]}\n"
        f"Historique : {chat_history}\n"
        f"Question : {question}\n"
        "Réponds UNIQUEMENT par 'sql', 'image' ou 'map'."
    )
    response = _llm().invoke(prompt)
    return response.content.strip().lower().split()[0]


def generate_sql(question: str, chat_history: list) -> str:
    schema = get_schema()
    prompt = f"""Tu es un analyste de données travaillant pour une entreprise.
Tu interagis avec un utilisateur qui pose des questions sur la base de données spatiale de l'entreprise (PostGIS).
À partir du schéma de table ci-dessous, écris une requête SQL qui répond à la question de l'utilisateur.
Tiens également compte de l'historique de la conversation pour formuler ta réponse.

Si la question concerne le temps, la date actuelle est : {NOW}.

La base de données suit des trajectoires de vie décomposées en épisodes de vie.
Il existe 4 types d'épisodes : familial, professionnel, loisir et résidentiel.
Un épisode a un début et une fin marqués par un événement, et les épisodes sont chaînés :
la fin d'un épisode est le début du suivant.

REGLES :
- Retourne UNIQUEMENT la requête SQL, sans backticks, sans explication
- N'utilise JAMAIS ST_DistanceSphere(), utilise ST_Distance(geom::geography, geom::geography)
- Pour convertir du texte en entier : CAST(NULLIF(regexp_replace(col, '\\D', '', 'g'), '') AS INTEGER)
- Pour compter des lignes, utilise TOUJOURS COUNT(*), jamais COUNT(nom_colonne)
- 'NA' est une valeur de commune littérale stockée dans la base (chaîne "NA"). Ne la traite jamais comme NULL, NaN ou une valeur manquante. Si l'utilisateur mentionne "NA", utilise WHERE commune = 'NA' ou équivalent.

<SCHEMA>{schema}</SCHEMA>

Utilise les noms de colonnes exacts du schéma, pas ceux des exemples.
Historique de conversation : {chat_history}

Avant d'écrire la requête SQL, tu dois :
1. Identifier les tables contenant les données demandées
2.Identifier quelle renomma
2. Identifier les jointures nécessaires pour relier ces tables
3. Écrire la requête seulement après ces deux étapes
Écris uniquement la requête SQL — pas de texte explicatif, pas de commentaires, pas de backticks.

Exemples :
Question : Quels sont les épisodes familiaux de la personne 5067 ?
SQL :
SELECT fe.pk_familial_episode, fe.date_debut, fe.date_fin, fe.statut_matrimonial, fe.nbenfant, fe.nbparent
FROM familial_episode fe
WHERE fe.fk_personne_id = 5067
ORDER BY fe.date_debut;

Question : Quels sont les épisodes résidentiels de la personne 5067 ?
SQL :
SELECT r.type_episode, r.date_debut, r.date_fin
FROM residential_episode r
WHERE r.fk_personne_id = 5067
ORDER BY r.date_debut;

Question : Quels sont les lieux de résidence successifs de la personne 5067 dans l'ordre chronologique ?
SQL :
SELECT r.type_episode, l.commune, r.date_debut, r.date_fin
FROM residential_episode r
JOIN localisation l ON r.fk_ref_loc = l.pk_ref_loc
WHERE r.fk_personne_id = 5067
ORDER BY r.date_debut;


Question : Top 10 des villes avec le plus d'épisodes résidentiels ?
SQL :
SELECT l.commune, COUNT(*) AS nb_episodes
FROM residential_episode r
JOIN localisation l ON r.fk_ref_loc = l.pk_ref_loc
GROUP BY l.commune
ORDER BY nb_episodes DESC
LIMIT 10;

Question : Quelles personnes ont vécu dans plus de 3 villes différentes ?
SQL :
WITH residential_count AS (
    SELECT r.fk_personne_id, COUNT(DISTINCT l.commune) AS nb_communes
    FROM residential_episode r
    JOIN localisation l ON r.fk_ref_loc = l.pk_ref_loc
    GROUP BY r.fk_personne_id
)
SELECT rc.fk_personne_id, rc.nb_communes
FROM residential_count rc
WHERE rc.nb_communes > 3;

Question : Quels épisodes professionnels se sont déroulés à moins de 50 km du lieu de naissance des personnes ? (limite 20)
SQL :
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

Historique : {chat_history}
Question : {question}
SQL :"""
    response = _llm().invoke(prompt)
    return response.content.replace("```sql", "").replace("```", "").strip()


def _format_sql_result(raw: str, sql: str = "") -> str:
    import ast
    import re
    try:
        parsed = ast.literal_eval(raw.strip())
        if not isinstance(parsed, list) or not parsed:
            return raw

        col_names = []
        if sql:
            select_match = re.search(r'SELECT\s+(.*?)\s+FROM', sql, re.IGNORECASE | re.DOTALL)
            if select_match:
                cols_raw = select_match.group(1)
                for part in cols_raw.split(","):
                    part = part.strip()
                    alias_match = re.search(r'\bAS\s+(\w+)\s*$', part, re.IGNORECASE)
                    if alias_match:
                        col_names.append(alias_match.group(1))
                    else:
                        col_names.append(part.split(".")[-1].split()[-1])

        lines = []
        for row in parsed:
            if isinstance(row, (tuple, list)):
                if col_names and len(col_names) == len(row):
                    lines.append(", ".join(f"{col_names[i]}={row[i]}" for i in range(len(row))))
                else:
                    lines.append(str(row))
            else:
                lines.append(str(row))
        return "\n".join(lines)
    except Exception:
        pass
    return raw


def generate_answer(question: str, sql: str, sql_result: str, chat_history: list) -> str:
    prompt = f"""Tu es un analyste de données. Réponds à la question en te basant EXCLUSIVEMENT sur le résultat SQL fourni.

REGLES ABSOLUES :
- N'invente AUCUNE donnée.
- Le résultat SQL ci-dessous est la source de vérité. S'il contient des lignes, il y a des données — ne dis JAMAIS qu'il n'y a pas de résultat si des lignes sont présentes.
- Si le résultat est vraiment vide ("[]" ou aucune ligne), dis-le explicitement.
- Ta réponse doit citer les valeurs exactes présentes dans le résultat.
- Ne donne pas de valeurs approximatives ou génériques comme "[ville]" ou "[nombre]".
- Rédige ta réponse finale en français.
- Présente les données sous forme de liste ou tableau lisible.

Question : {question}

Résultat SQL (source de vérité — contient les vraies données) :
{sql_result}

Réponds en français en présentant les données du résultat ci-dessus. Termine avec la requête SQL utilisée :
```sql
{sql}
```"""
    response = _llm().invoke(prompt)
    return response.content


def generate_geojson_sql(question: str, chat_history: list, error: str = None) -> str:
    schema = get_schema()
    error_block = f"\nPrevious error: {error}\nFix it." if error else ""

    prompt = f"""Tu es un expert SQL PostGIS.
Génère UNIQUEMENT une requête SQL complète qui retourne un GeoJSON FeatureCollection.
Sans backticks, sans explication.

CORRESPONDANCE DES TABLES — respecte ceci exactement, ne substitue jamais une table à une autre :
- épisodes résidentiels   -> table : residential_episode,    colonne fk vers localisation : fk_ref_loc
- épisodes professionnels -> table : professionnal_episode,  colonne fk vers localisation : fk_ref_loc
- épisodes de loisir      -> table : loisir_episode,         colonne fk vers localisation : fk_ref_loc
- épisodes familiaux      -> table : familial_episode,       PAS de fk_ref_loc direct.
  Pour obtenir la localisation d'un épisode familial, tu DOIS passer par familial_event :
  familial_episode fe
  JOIN familial_event fev ON fev.fk_familial_episode = fe.pk_familial_episode
  JOIN localisation l ON fev.fk_ref_loc = l.pk_ref_loc

REGLES :
- la colonne geom est UNIQUEMENT dans la table localisation (alias l), jamais dans la table épisode.
- 'NA' est une chaîne de ville littérale, jamais NULL.
- Ne réutilise jamais des alias déjà utilisés.
- N'utilise jamais de fonctions fenêtre (ROW_NUMBER, RANK, etc.) directement dans json_build_object ou json_agg.
- Calcule toujours les fonctions fenêtre dans un CTE ou une sous-requête d'abord.
- Si aucune personne spécifique n'est mentionnée, ne filtre PAS par id de personne — retourne tous les épisodes correspondants.
- Pour les épisodes familiaux, n'essaie JAMAIS de joindre familial_episode directement à localisation.
- Ne génère JAMAIS de CTE ou de jointure vers des tables non liées à la question posée.
- CRITIQUE : pour les épisodes RESIDENTIELS, utilise UNIQUEMENT residential_episode + localisation. N'utilise JAMAIS residential_event, residential_trajectory, familial_episode ou familial_event pour une question sur les épisodes résidentiels.

Schéma :
{schema}
Exemple — carte des épisodes familiaux de la personne 1234 :
SELECT json_build_object(
    'type', 'FeatureCollection',
    'features', json_agg(
        json_build_object(
            'type', 'Feature',
            'geometry', ST_AsGeoJSON(l.geom)::json,
            'properties', json_build_object(
                'commune', l.commune,
                'annee', fev.annee,
                'type_event', fev.type_event,
                'fk_personne_id', fev.fk_personne_id
            )
        )
    )
) AS geojson
FROM familial_episode fe
JOIN familial_event fev ON fev.fk_familial_episode = fe.pk_familial_episode
JOIN localisation l ON fev.fk_ref_loc = l.pk_ref_loc
WHERE fev.fk_personne_id = 1234;

Historique : {chat_history}
Question : {question}{error_block}
SQL :"""

    response = _llm().invoke(prompt)
    sql = response.content.replace("```sql", "").replace("```", "").strip()
    sql = re.sub(r'\b(?!l\.)\w+\.geom\b', 'l.geom', sql)
    return sql


def generate_graph_sql(question: str) -> str:
    schema = get_schema()
    prompt = f"""Tu es un expert SQL PostGIS. Ecris UNE SEULE requete SQL simple pour repondre a la question.

REGLES ABSOLUES :
- Retourne UNIQUEMENT la requete SQL brute, sans backticks, sans explication, sans commentaires
- Maximum 2 colonnes : une colonne categorielle/temporelle + une colonne COUNT(*) ou SUM()
- INTERDIT : jointures avec des tables non liees a la question
- INTERDIT : colonnes geometry, geom, ST_*
- Utilise UNIQUEMENT les tables et colonnes qui existent dans le schema ci-dessous
- Pour une evolution temporelle, GROUP BY sur une colonne de date/annee de la table principale

EXEMPLES :
Question : evolution du nombre d episodes professionnels par annee
SQL :
SELECT EXTRACT(YEAR FROM date_debut) AS annee, COUNT(*) AS nb_episodes
FROM professionnal_episode
WHERE date_debut IS NOT NULL
GROUP BY annee
ORDER BY annee;

Question : repartition des types d episodes professionnels
SQL :
SELECT type_episode, COUNT(*) AS nb
FROM professionnal_episode
GROUP BY type_episode
ORDER BY nb DESC;

Question : nombre d episodes residentiels par annee
SQL :
SELECT EXTRACT(YEAR FROM date_debut) AS annee, COUNT(*) AS nb_episodes
FROM residential_episode
WHERE date_debut IS NOT NULL
GROUP BY annee
ORDER BY annee;

<SCHEMA>{schema}</SCHEMA>

Question : {question}
SQL :"""
    response = _llm().invoke(prompt)
    sql = response.content.replace("```sql", "").replace("```", "").strip()
    first_select = re.search(r'(SELECT\b.*)', sql, re.IGNORECASE | re.DOTALL)
    if first_select:
        sql = first_select.group(1).strip()
    return sql
def run_graph(question: str) -> str:
    import pandas as pd

    sql = generate_graph_sql(question)

    raw = mcp_call("run_graph_sql", {"query": sql})
    if raw.startswith("ERREUR"):
        raise ValueError(raw)

    records = json.loads(raw)
    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError("The SQL query returned no data.")

    columns_info = ", ".join([f"{col} ({df[col].dtype})" for col in df.columns])
    sample = df.head(5).to_string(index=False)

    full_prompt = f"""Génère uniquement du code Python utilisant matplotlib.
LE CODE DOIT ETRE IMMEDIATEMENT EXECUTABLE.
Pas de texte, pas de Markdown, pas de balises ```.
N'appelle JAMAIS plt.savefig(), plt.show() ou plt.close().
N'importe rien (pandas, matplotlib, io sont déjà disponibles).

Le DataFrame s'appelle df et est DEJA CHARGE. Ne le recharge pas.
Colonnes disponibles : {columns_info}
Échantillon de données :
{sample}

Utilise uniquement les colonnes listées ci-dessus.
Génère un graphique adapté aux données pour répondre à la question.
plt.figure(figsize=(10, 6)) doit être la première ligne.
Termine par plt.tight_layout().

Question : {question}
Code Python :"""

    response = _llm().invoke(full_prompt)
    code = response.content.replace("```python", "").replace("```", "").strip()
    code = "\n".join(
        line for line in code.splitlines()
        if "plt.show()" not in line
        and "plt.savefig(" not in line
        and "plt.close(" not in line
    )

    plt.close("all")
    exec(code, {"plt": plt, "pd": pd, "df": df})
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close("all")
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def generate_titre(question: str) -> str:
    prompt = f"Génère un titre court et concis en français pour une carte ou un graphique basé sur : {question}\nTitre :"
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
            import traceback
            import pandas as pd
            try:
                with st.spinner("[1/5] Generation du SQL..."):
                    sql = generate_graph_sql(user_query)
                st.success(f"[1/5] SQL genere")
                with st.expander("SQL graphique"):
                    st.code(sql, language="sql")

                with st.spinner("[2/5] Execution SQL via MCP..."):
                    raw = mcp_call("run_graph_sql", {"query": sql})
                st.success(f"[2/5] MCP repond")
                with st.expander("Reponse MCP brute"):
                    st.write(raw[:500])

                if raw.startswith("ERREUR"):
                    raise ValueError(raw)

                with st.spinner("[3/5] Construction du DataFrame..."):
                    records = json.loads(raw)
                    df = pd.DataFrame(records)
                st.success(f"[3/5] DataFrame : {df.shape[0]} lignes, colonnes={list(df.columns)}")

                if df.empty:
                    raise ValueError("La requete SQL n'a retourne aucun resultat.")

                columns_info = ", ".join([f"{col} ({df[col].dtype})" for col in df.columns])
                sample = df.head(5).to_string(index=False)

                full_prompt = f"""Génère uniquement du code Python utilisant matplotlib.
LE CODE DOIT ETRE IMMEDIATEMENT EXECUTABLE.
Pas de texte, pas de Markdown, pas de balises ```.
N'appelle JAMAIS plt.savefig(), plt.show() ou plt.close().
N'importe rien (pandas, matplotlib, io sont déjà disponibles).

Le DataFrame s'appelle df et est DEJA CHARGE. Ne le recharge pas.
Colonnes disponibles : {columns_info}
Échantillon de données :
{sample}

Utilise uniquement les colonnes listées ci-dessus.
Génère un graphique adapté aux données pour répondre à la question.
plt.figure(figsize=(10, 6)) doit être la première ligne.
Termine par plt.tight_layout().

Question : {user_query}
Code Python :"""

                with st.spinner("[4/5] Generation du code matplotlib par le LLM..."):
                    code_response = _llm().invoke(full_prompt)
                    code = code_response.content.replace("```python", "").replace("```", "").strip()
                    code = "\n".join(
                        line for line in code.splitlines()
                        if "plt.show()" not in line
                        and "plt.savefig(" not in line
                        and "plt.close(" not in line
                    )
                st.success("[4/5] Code matplotlib genere")
                with st.expander("Code matplotlib genere"):
                    st.code(code, language="python")

                with st.spinner("[5/5] Execution du code et rendu..."):
                    plt.close("all")
                    exec(code, {"plt": plt, "pd": pd, "df": df})
                    buf = io.BytesIO()
                    plt.savefig(buf, format="png", bbox_inches="tight")
                    plt.close("all")
                    buf.seek(0)
                    img_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
                st.success("[5/5] Graphique rendu")

                image_data = img_b64.split(",")[1]
                st.image(Image.open(io.BytesIO(base64.b64decode(image_data))))
                response = img_b64

            except Exception as e:
                response = f"Erreur graphique : {e}"
                st.error(response)
                with st.expander("Traceback complet"):
                    st.code(traceback.format_exc())

        elif "map" in route:
            with st.spinner("Generation de la carte..."):
                try:
                    titre = generate_titre(user_query)
                    geo_sql = generate_geojson_sql(user_query, st.session_state.chat_history)

                    with st.expander("Requete SQL GeoJSON"):
                        st.code(geo_sql, language="sql")

                    raw_result = mcp_call("run_geojson_sql", {"query": geo_sql})

                    if raw_result.startswith("ERREUR"):
                        st.warning(f"Erreur SQL, tentative de correction... ({raw_result[:200]})")
                        geo_sql = generate_geojson_sql(user_query, st.session_state.chat_history, error=raw_result)
                        with st.expander("Requete SQL GeoJSON (corrigee)"):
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


                    sql = generate_sql(user_query, st.session_state.chat_history)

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
                        formatted_result = _format_sql_result(sql_result, sql)
                        response = generate_answer(user_query, sql, formatted_result, st.session_state.chat_history)
                        st.markdown(response)
                except Exception as e:
                    response = f"Erreur : {e}"
                    st.error(response)

    if isinstance(response, dict):
        st.session_state.chat_history.append(AIMessage(content=[response]))
    elif response:
        st.session_state.chat_history.append(AIMessage(content=response))