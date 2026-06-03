# PostGIS Chat — Ollama + MCP

Application Streamlit de chat avec une base de données spatiale PostGIS, utilisant un LLM local via Ollama et un serveur MCP pour l'accès à la base.

## Architecture

```
app.py              Client Streamlit + logique LLM (Ollama)
mcp_server.py       Serveur MCP (FastMCP, transport stdio)
.env                Variables d'environnement
requirements.txt    Dependances Python
```

Le client Streamlit lance le serveur MCP en sous-processus stdio a chaque appel d'outil. Pas besoin de le demarrer manuellement.

```
Streamlit (app.py)
    |
    |-- route_query()  -->  Ollama (llama3)
    |-- generate_sql() -->  Ollama
    |
    |-- mcp_call("run_sql")       -->  mcp_server.py --> PostgreSQL
    |-- mcp_call("get_schema")    -->  mcp_server.py --> PostgreSQL
    |-- mcp_call("run_geojson_sql") -> mcp_server.py --> PostgreSQL
```

## Prerequis

- Python 3.10+
- PostgreSQL avec extension PostGIS
- [Ollama](https://ollama.com) installe et en cours d'execution

## Installation

### 1. Cloner et installer les dependances

```bash
git clone <votre-repo>
cd <votre-repo>
pip install -r requierement.txt
```

### 2. Configurer l'environnement

```bash
cp .env.example .env
```

Editer `.env` :

```env
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_USER=your_user
POSTGRES_PASSWORD=your_password
POSTGRES_DATABASE=your_database

OLLAMA_MODEL=llama3.2
```

### 3. Installer et lancer Ollama

```bash
# Installer Ollama (Ubuntu)
curl -fsSL https://ollama.com/install.sh | sh

# Telecharger le modele
ollama pull llama3.2 or llama3

# Ollama tourne automatiquement en service systemd apres installation
# Pour verifier :
ollama list
```

Modeles recommandes selon votre RAM :

| RAM disponible | Modele recommande |
|---|---|
| 8 GB | llama3.2:3b |
| 16 GB | llama3 (8b) |


Pour changer de modele, modifier `OLLAMA_MODEL` dans `.env`.

### 4. Lancer l'application

```bash
streamlit run app.py
```

Ouvrir `http://localhost:8501` dans le navigateur.

## Utilisation

### Connexion a la base

Cliquer sur **"Connecter et charger le schema"** dans le panneau lateral. Le schema PostGIS s'affiche une fois connecte.

### Types de questions supportees

**Requetes SQL** — questions sur les donnees :
```
Quels sont les lieux de residence successifs de la personne 5067 ?
Combien d'episodes professionnels ont eu lieu a Paris ?
Quelles personnes ont vecu dans plus de 3 communes differentes ?
```

**Graphiques** — visualisations matplotlib :
```
Montre la distribution des durees des episodes residentiels
Fais un graphique du nombre d'episodes par type
```

**Cartes** — visualisations geographiques Folium :
```
Montre sur une carte les lieux de residence
Affiche les episodes professionnels en Ile-de-France
```

Le LLM route automatiquement chaque question vers le bon type de reponse.

## Outils MCP exposes

Le serveur `mcp_server.py` expose trois outils :

`get_schema` — retourne le schema complet de la base (tables, colonnes, colonnes geometriques).

`run_sql(query)` — execute une requete SQL et retourne le resultat en string.

`run_geojson_sql(query)` — execute une requete SQL qui retourne du GeoJSON (pour les cartes).

## Problemes courants

**Ollama ne repond pas**

```bash
# Verifier que le service tourne
systemctl status ollama

# Relancer si necessaire
ollama serve
```

**Erreur de connexion PostgreSQL**

Verifier que les variables dans `.env` sont correctes et que PostgreSQL accepte les connexions :

```bash
psql -h $POSTGRES_HOST -U $POSTGRES_USER -d $POSTGRES_DATABASE
```

**Le modele genere du SQL invalide**

Les modeles plus petits (3b) produisent parfois du SQL incorrect sur des schemas complexes. Passer a un modele plus grand (`llama3.1:70b`) ou utiliser `deepseek-coder` :

```bash
ollama pull deepseek-coder:6.7b
# puis dans .env : OLLAMA_MODEL=deepseek-coder:6.7b
```

**La carte ne s'affiche pas**

Ouvrir l'expander "Resultat brut" pour voir ce que la base a retourne. Si la requete GeoJSON generee est incorrecte, la reformuler en ajoutant des precisions geographiques dans la question.

## Structure de la base de donnees attendue

L'application est concue pour une base de trajectoires de vie avec :

- `residential_episode` — episodes residentiels
- `familial_episode` / `familial_event`
- `professionnal_episode` / `professionnal_event`
- `leisure_episode`
- `localisation` — table de reference geographique avec colonne `geom` (PostGIS)
- `personne`

Les colonnes geometriques doivent etre enregistrees dans `public.geometry_columns`.

## Modifier le modele Ollama en cours de session

Modifier `OLLAMA_MODEL` dans `.env` et relancer `streamlit run app.py`. Il n'est pas necessaire de redemarrer Ollama.