
# Diagramme UML de séquence – Puls-Events

Ce diagramme décrit le traitement d'une question utilisateur
dans le système RAG Puls-Events.

```mermaid
sequenceDiagram
    autonumber

    actor U as Utilisateur
    participant S as Streamlit
    participant A as FastAPI
    participant R as RAGService
    participant M as Mistral API
    participant E as Hugging Face MiniLM
    participant F as FAISS

    U->>S: Saisir une question
    S->>A: POST /ask avec X-API-Key
    A->>A: Authentification et validation Pydantic
    A->>R: poser_question(question)

    R->>M: Classifier l'intention
    M-->>R: EVENEMENT / CONFIRMATION / HORS_SUJET

    alt Intention EVENEMENT
        R->>E: Vectoriser la question
        E-->>R: Embedding 384 dimensions

        R->>F: Recherche des 100 chunks proches
        F-->>R: Documents et métadonnées

        R->>R: Filtrer dates et doublons
        R->>R: Conserver 5 événements maximum

        alt Événements trouvés
            R->>M: Prompt + contexte OpenAgenda
            M-->>R: Réponse générée
        else Aucun événement
            R->>R: Réponse sans résultat
        end

    else Intention CONFIRMATION
        R->>R: Réponse de clarification
    else Intention HORS_SUJET
        R->>R: Réponse de redirection
    end

    R-->>A: Réponse et sources
    A-->>S: JSON
    S-->>U: Affichage de la réponse
```
