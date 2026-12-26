from documents import documents
from search import create_search_index, search_documents


def main():
    print("Loading semantic search engine...")

    index = create_search_index(documents)

    print("Search engine ready!")
    print("\nEnter a search query (type 'exit' to quit).")

    while True:
        query = input("\nSearch: ").strip()

        if query.lower() == "exit":
            print("Goodbye!")
            break

        if not query:
            print("Please enter a search query.")
            continue

        results = search_documents(query, documents, index)

        print("\nTop matching results:")

        for result in results:
            print(f"\nSimilarity: {result['score']:.4f}")
            print(result["document"]["text"])


if __name__ == "__main__":
    main()