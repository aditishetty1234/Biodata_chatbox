from sentence_transformers import SentenceTransformer, util

# Read biodata
with open("biodata.txt", "r", encoding="utf-8") as file:
    biodata = file.read()

# Split biodata into lines
knowledge = [line.strip() for line in biodata.split("\n") if line.strip()]

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert biodata into vectors
knowledge_embeddings = model.encode(knowledge, convert_to_tensor=True)

print("=" * 40)
print("      BIODATA CHATBOT")
print("=" * 40)
print("Type 'exit' to quit.\n")

while True:

    question = input("You: ")

    if question.lower() == "exit":
        print("Bot: Goodbye!")
        break

    question_embedding = model.encode(question, convert_to_tensor=True)

    scores = util.cos_sim(question_embedding, knowledge_embeddings)

    best_match = scores.argmax().item()

    print("Bot:", knowledge[best_match])
    print()