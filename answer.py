import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from search import hybrid_search_with_rerank
from groq import Groq

# Charge les variables du fichier .env
load_dotenv()


def format_context(passages_rerankes):
    """Formate le contexte extrait adapté aux articles de recherche."""
    contexte_formate = ""

    for idx, doc in enumerate(passages_rerankes, 1):
        # Récupération des métadonnées scientifiques générées à l'ingestion
        nom_fichier = doc.metadata.get("fichier", "Document inconnu")
        section = doc.metadata.get("section_id", "Général")
        
        page_brute = doc.metadata.get("page")
        page_affichee = page_brute + 1 if isinstance(page_brute, int) else "Inconnue"

        contexte_formate += (
            f"--- Source [{idx}] {nom_fichier} (Section: {section}) - Page {page_affichee} ---\n"
            f"{doc.page_content}\n\n"
        )

    return contexte_formate


def generate_sourced_answer(question: str) -> str:
    try:
        # 1. Recherche locale hybride (BM25 + Dense + Reranking)
        passages_rerankes = hybrid_search_with_rerank(question)
    except Exception as e:
        return f" Erreur lors de la recherche locale : {e}"

    if not passages_rerankes:
        return "Aucun document pertinent trouvé pour cette question dans la base de connaissances."

    contexte_formate = format_context(passages_rerankes)

    try:
        # ============================================================
        # 2. RÉCUPÉRATION DE LA CLÉ API GROQ ET INITIALISATION
        # ============================================================
        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        if not api_key:
            return " Erreur : La variable GROQ_API_KEY est introuvable ou vide dans votre fichier .env."

        client = Groq(api_key=api_key)

        # ============================================================
        # 3. CONSTRUCTION DU PROMPT
        # ============================================================
        prompt_template = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    (
                        "Tu es un assistant de recherche scientifique expert.\n"
                        "Réponds à la question en utilisant UNIQUEMENT le contexte fourni ci-dessous, extrait d'articles scientifiques.\n"
                        "Tu dois impérativement citer la source (ex: [Nom du fichier, Page Y]) pour chaque affirmation.\n"
                        "Règle absolue de votre mission : ZÉRO INVENTION. "
                        "Si le contexte ne contient pas explicitement la réponse, réponds exactement : "
                        "'Je n'ai pas trouvé d'information pertinente dans les documents fournis.'\n"
                        "Réponds en français de manière claire, rigoureuse et concise."
                    ),
                ),
                (
                    "human",
                    "Question : {question}\n\nContexte :\n{contexte}",
                ),
            ]
        )

        messages = prompt_template.format_messages(
            question=question,
            contexte=contexte_formate
        )

        full_prompt_text = "\n".join([msg.content for msg in messages])

        # ============================================================
        # 4. APPEL À L'API VIA LE CLIENT GROQ
        # ============================================================
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": full_prompt_text,
                }
            ],
            model="openai/gpt-oss-120b",  # Modèle cloud de production
            temperature=0.1,             # Basse pour minimiser les hallucinations
            max_tokens=2048,
        )

        # ============================================================
        # 5. EXTRACTION DE LA RÉPONSE (Correction apportée ici)
        # ============================================================
        return chat_completion.choices[0].message.content

    except Exception as e:
        return f" Erreur de communication avec l'IA via Groq : {e}"


if __name__ == "__main__":
    print("=" * 60)
    print("🤖 ASSISTANT DE RECHERCHE IA - ARTICLES SCIENTIFIQUES v1")
    print("Tapez 'quitter' ou 'exit' pour fermer le programme.")
    print("=" * 60)

    while True:
        user_question = input("\n Posez votre question : ").strip()

        if user_question.lower() in ["quitter", "exit"]:
            print(" Fermeture de l'assistant. Bon succès pour le rendu de votre TP !")
            break

        if not user_question:
            continue

        print(" Recherche sémantique et génération de la réponse par l'IA...")
        reponse_ia = generate_sourced_answer(user_question)

        print("\n Réponse rédigée par l'IA :")
        print(reponse_ia)
        print("-" * 60)
