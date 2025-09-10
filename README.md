q# Codebase RAG Search PoC

This project is a Proof of Concept (PoC) demonstrating a **Retrieval-Augmented Generation (RAG)** system for querying a codebase using natural language. It directly addresses the technical challenges of creating a **Memory Control Plane (MCP)** for "vibe coders" by leveraging a vector database to provide instant, contextual answers.

It shows the foundational components for a tool that can help AI coders produce better code with fewer headaches by making a codebase's collective knowledge easily accessible.

### **Core Technologies Used**

  * **Qdrant**: The high-performance vector database used to store and search through code snippets.
  * **LangChain**: A framework that simplifies the creation of RAG pipelines.
  * **Sentence-Transformers**: Used to convert code and natural language questions into vector embeddings for semantic search.
  * **Docker**: Used to run the Qdrant database with minimal setup.

### **How It Works**

The system operates in two main phases:

1.  **Ingestion (`ingest.py`)**: The script reads all Python files from a chosen codebase (in this case, the Flask framework), splits them into small, manageable chunks, and then creates vector embeddings for each chunk. These embeddings are stored in a Qdrant collection, essentially creating a searchable "memory" of the entire codebase.

2.  **Querying (`query.py`)**: A user provides a natural language question through the command line. The script converts this question into a vector and performs a **semantic search** in Qdrant to find the most relevant code chunks. The retrieved code snippets are then presented as the answer. In a full-featured application, this context would be used by a Large Language Model (LLM) to generate a more detailed, human-like response.

### **Setup and Demo**

#### **1. Prerequisites**

  * **Python 3.8+**
  * **Docker**: To run the Qdrant database.

#### **2. Installation**

Clone this repository and install the required libraries:

```bash
git clone [Your GitHub Repository URL]
cd codebase-rag-poc
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

#### **3. Run Qdrant**

Start the Qdrant database using Docker:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

#### **4. Ingest the Codebase**

First, clone the Flask repository (or any other Python project you want to test):

```bash
git clone https://github.com/pallets/flask.git
```

Then, run the ingestion script. This will take a few minutes as it processes the code:

```bash
python ingest.py
```

#### **5. Query the Codebase**

Now you can ask questions about the codebase directly from the command line:

```bash
python query.py "How do you define a route in Flask?"
```

**Example Output**

```
Searching for: 'How do you define a route in Flask?'
--- Retrieved Context ---
Source: flask/blueprints.py
Code:
    def route(self, rule: str, **options: t.Any) -> t.Callable:
        """Like :meth:`~flask.Flask.route` but for a blueprint. The
        :meth:`~flask.Flask.route` decorator is actually a shortcut to
        calling :meth:`~flask.Blueprint.add_url_rule` with the rule and
        endpoint from the decorator.

        :param rule: The URL rule as string.
        :param options: The options to be forwarded to the underlying
        :py:func:`werkzeug.routing.Rule` object.
        """
        def decorator(f: t.Callable) -> t.Callable:
            endpoint = options.pop("endpoint", f.__name__)
            self.add_url_rule(rule, endpoint, f, **options)
            return f

        return decorator

--------------------------
This context can be used to generate a more detailed answer with a Large Language Model (LLM).
For example, a prompt could be: 'Based on the following code snippets, answer the question: [original query]'.
```

