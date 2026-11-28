import dotenv
from sentence_transformers import SentenceTransformer, util
dotenv.load_dotenv()

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def get_embedding(corpus):
    return  model.encode(corpus)

def find_closest(query, sentences):
    query_embeddings = get_embedding(query)
    doc_embeddings = get_embedding(sentences)

    closest_index = 0
    closest_score = -1

    for index, vector in enumerate(doc_embeddings):
        similarity = util.cos_sim(vector, query_embeddings).item()

        if similarity > closest_score:
            closest_index = index          # Corrected: assign the index
            closest_score = similarity     # Corrected: assign the similarity score

    return sentences[closest_index]

def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]

    query = 'I am feeling great today'
    closest_sentence = find_closest(query, sentences)
    print(closest_sentence)

    print(
        util.semantic_search(
            get_embedding(query),
            get_embedding(sentences),
            top_k=2
                             )
    )

# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    main()

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
