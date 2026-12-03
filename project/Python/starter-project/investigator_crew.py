import json
import os
from pathlib import Path

from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.tools import tool
from dotenv import load_dotenv

from gen_ai_hub.document_grounding.client import RetrievalAPIClient
from gen_ai_hub.document_grounding.models.retrieval import (
    RetrievalSearchConfiguration,
    RetrievalSearchFilter,
    RetrievalSearchInput,
)
from gen_ai_hub.proxy.native.sap.client import RPTClient


# Charger le fichier .env situé dans le même dossier que ce script.
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)


# Outil 1 : prédiction des valeurs avec SAP RPT-1.
@tool("call_rpt1")
def call_rpt1(payload: dict) -> str:
    """Prédit les valeurs manquantes dans les données des objets volés.

    Args:
        payload: Dictionnaire contenant les données et les champs à prédire.

    Returns:
        Résultat de la prédiction au format JSON, ou message d'erreur.
    """
    try:
        rpt1_client = RPTClient()

        response = rpt1_client.predict(
            body=payload,
            model_name="sap-rpt-1-large",
        )

        if response is None:
            return "Erreur : RPT-1 n'a retourné aucune réponse."

        if hasattr(response, "model_dump"):
            return json.dumps(
                response.model_dump(),
                indent=2,
                ensure_ascii=False,
            )

        if isinstance(response, dict):
            return json.dumps(response, indent=2, ensure_ascii=False)

        return f"Erreur : type de réponse RPT-1 inattendu : {type(response).__name__}"

    except Exception as e:
        return f"Erreur lors de l'appel à RPT-1 : {e}"


# Outil 2 : recherche dans les documents avec le service de grounding.
@tool("call_grounding_service")
def call_grounding_service(user_question: str) -> str:
    """Recherche des passages de documents pertinents pour une question.

    Args:
        user_question: Question utilisée pour rechercher les documents.

    Returns:
        Résultats de la recherche au format JSON, ou message d'erreur.
    """
    repository_id = os.getenv("GROUNDING_REPOSITORY_ID")

    if not repository_id:
        return "Erreur : GROUNDING_REPOSITORY_ID n'est pas défini dans .env."

    try:
        retrieval_client = RetrievalAPIClient()

        search_filter = RetrievalSearchFilter(
            id="vector",
            dataRepositoryType="vector",
            dataRepositories=[repository_id],
            searchConfiguration=RetrievalSearchConfiguration(
                maxChunkCount=5,
            ),
        )

        search_input = RetrievalSearchInput(
            query=user_question,
            filters=[search_filter],
        )

        response = retrieval_client.search(search_input)

        return json.dumps(
            response.model_dump(),
            indent=2,
            ensure_ascii=False,
        )

    except Exception as e:
        return f"Erreur lors de l'appel au service de grounding : {e}"


# Outil 3 : recherche sur le web avec Sonar Pro.
@tool("call_sonar_pro_search")
def call_sonar_pro_search(search_query: str) -> str:
    """Recherche sur le web des informations utiles pour l'enquête.

    Args:
        search_query: Question à rechercher sur le web.

    Returns:
        Résultat textuel de la recherche, ou message d'erreur.
    """
    from litellm import completion
    from litellm.types.utils import Choices, ModelResponse

    try:
        response = completion(
            model="sap/sonar-pro",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Tu es un assistant de recherche spécialisé dans les "
                        "enquêtes. Recherche des informations fiables et récentes. "
                        "Indique les sources lorsqu'elles sont disponibles et "
                        "signale les incertitudes."
                    ),
                },
                {
                    "role": "user",
                    "content": search_query,
                },
            ],
            temperature=0.2,
            stream=False,
        )

        if not isinstance(response, ModelResponse):
            return "Erreur : une réponse non diffusée était attendue."

        if not response.choices:
            return "Erreur : le modèle n'a retourné aucun résultat."

        choice = response.choices[0]

        if not isinstance(choice, Choices):
            return "Erreur : type de résultat du modèle inattendu."

        result = choice.message.content

        if not isinstance(result, str) or not result.strip():
            return "Erreur : le modèle n'a retourné aucun contenu textuel."

        return result

    except Exception as e:
        return f"Erreur lors de la recherche avec Sonar Pro : {e}"


@CrewBase
class InvestigatorCrew:
    """Équipe d'agents chargée de l'enquête."""

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    # Agent 1 : estimation des pertes.
    @agent
    def appraiser_agent(self) -> Agent:
        return Agent(
            config=self.agents_config["appraiser_agent"],  # pyright: ignore[reportArgumentType]
            verbose=True,
            tools=[call_rpt1],
        )

    # Tâche 1 : estimation des pertes.
    @task
    def appraise_loss_task(self) -> Task:
        return Task(  # pyright: ignore[reportCallIssue]
            config=self.tasks_config["appraise_loss_task"],  # pyright: ignore[reportArgumentType]
        )

    # Agent 2 : analyse des preuves documentaires.
    @agent
    def evidence_analyst_agent(self) -> Agent:
        return Agent(
            config=self.agents_config["evidence_analyst_agent"],  # pyright: ignore[reportArgumentType]
            verbose=True,
            tools=[call_grounding_service],
        )

    # Tâche 2 : analyse des preuves.
    @task
    def analyze_evidence_task(self) -> Task:
        return Task(  # pyright: ignore[reportCallIssue]
            config=self.tasks_config["analyze_evidence_task"],  # pyright: ignore[reportArgumentType]
        )

    # Agent 3 : recherche d'informations publiques.
    @agent
    def intelligence_researcher_agent(self) -> Agent:
        return Agent(
            config=self.agents_config["intelligence_researcher_agent"],  # pyright: ignore[reportArgumentType]
            verbose=True,
            tools=[call_sonar_pro_search],
        )

    # Tâche 3 : recherche sur les réseaux criminels.
    @task
    def research_criminal_network(self) -> Task:
        return Task(  # pyright: ignore[reportCallIssue]
            config=self.tasks_config["research_criminal_network"],  # pyright: ignore[reportArgumentType]
        )

    # Agent 4 : synthèse et conclusion de l'enquête.
    @agent
    def lead_detective_agent(self) -> Agent:
        return Agent(
            config=self.agents_config["lead_detective_agent"],  # pyright: ignore[reportArgumentType]
            verbose=True,
        )

    # Tâche 4 : conclusion de l'enquête.
    @task
    def solve_crime(self) -> Task:
        return Task(  # pyright: ignore[reportCallIssue]
            config=self.tasks_config["solve_crime"],  # pyright: ignore[reportArgumentType]
        )

    @crew
    def crew(self) -> Crew:
        """Crée une équipe qui exécute les tâches dans l'ordre."""
        return Crew(
            agents=self.agents,  # pyright: ignore[reportAttributeAccessIssue]
            tasks=self.tasks,  # pyright: ignore[reportAttributeAccessIssue]
            process=Process.sequential,
            verbose=True,
        )
