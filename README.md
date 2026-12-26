# Smart Semantic Search

A lightweight semantic search engine built with Python, Sentence Transformers, and FAISS. It retrieves relevant documents based on meaning rather than relying only on exact keyword matches.

## Features

- Converts text documents into numerical embeddings.
- Uses the `all-MiniLM-L6-v2` model for sentence embeddings.
- Builds a FAISS vector index for similarity search.
- Retrieves the top three most relevant documents.
- Supports repeated searches through a command-line interface.
- Includes automated tests using simulated model and index dependencies.

## Tech Stack

- Python 3.13
- Sentence Transformers
- FAISS CPU
- NumPy
- Pytest

## How It Works

1. A collection of text documents is loaded.
2. Sentence Transformers converts each document into a 384-dimensional embedding.
3. FAISS stores the embeddings in a vector index.
4. A user enters a search query.
5. The query is converted into an embedding.
6. FAISS compares the query embedding with document embeddings using cosine similarity.
7. The three most relevant documents are returned.

## Project Structure

```text
smart-semantic-search/
├── main.py
├── documents.py
├── search.py
├── requirements.txt
├── .gitignore
├── README.md
└── tests/
    └── test_search.py
```

## Setup

Clone the repository:

```bash
git clone https://github.com/aditiz11/smart-semantic-search.git
cd smart-semantic-search
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The first run may download the sentence embedding model. Subsequent runs can reuse the locally cached model.

## Run the Application

```bash
python main.py
```

Enter a search query when prompted. Type `exit` to close the application.

## Run Tests

```bash
python -m pytest -v
```

The automated tests use fake model and index components to test the search logic without running actual embedding inference.

## Example Queries

- How can I manage containers?
- I want to learn about cloud computing.
- How do computers understand human language?

## Model

`sentence-transformers/all-MiniLM-L6-v2`

The model generates 384-dimensional sentence embeddings and is loaded locally.

## Screenshots

### Semantic Search in Action
![Semantic Search Results](screenshots/semantic-search.png)

### Automated Tests
![Pytest Results](screenshots/test-results.png)

## Limitations

- Uses a small predefined document collection.
- Runs locally through a command-line interface.
- Does not include a web interface or database.
- Search quality depends on the embedding model and available documents.

## Future Improvements

- Support uploading custom documents.
- Add document persistence.
- Build a FastAPI interface.
- Support larger document collections.

## License

This project is available under the MIT License.