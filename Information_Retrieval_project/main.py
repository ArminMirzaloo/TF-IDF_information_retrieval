import os
import re
import math

# ---------- SIMPLE ENGLISH STOP WORDS ----------
ENGLISH_STOP_WORDS = {
    'a', 'an', 'the', 'and', 'or', 'if', 'in', 'on', 'at', 'for', 'with', 'without',
    'is', 'are', 'was', 'were', 'be', 'been', 'to', 'of', 'that', 'this', 'these', 'those',
    'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them',
    'my', 'your', 'his', 'her', 'its', 'our', 'their'
}

# ---------- LOAD ALL TEXT FILES ----------
folder_path = "text_files"
documents = {}
for filename in os.listdir(folder_path):
    if filename.endswith(".txt"):
        file_path = os.path.join(folder_path, filename)
        with open(file_path, "r", encoding="utf-8") as f:
            documents[filename] = f.read()

# ---------- CLEAN TEXT FUNCTION ----------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    words = [word for word in words if word not in ENGLISH_STOP_WORDS]
    return words

# ---------- CLEAN ALL DOCUMENTS ----------
cleaned_documents = {filename: clean_text(content) for filename, content in documents.items()}

# ---------- CALCULATE DF ----------
df = {}
for words in cleaned_documents.values():
    unique_words = set(words)
    for word in unique_words:
        df[word] = df.get(word, 0) + 1

# ---------- CALCULATE IDF ----------
N = len(cleaned_documents)
idf = {word: math.log(N / df_count) for word, df_count in df.items()}

# ---------- CALCULATE TF-IDF FOR EACH DOCUMENT ----------
tfidf_documents = {}
for doc_name, words in cleaned_documents.items():
    tf_counts = {}
    for word in words:
        tf_counts[word] = tf_counts.get(word, 0) + 1
    
    tfidf_vector = {}
    for word, count in tf_counts.items():
        tf = math.log(1 + count)  # classic log-scaled TF
        tfidf_vector[word] = tf * idf[word]
    tfidf_documents[doc_name] = tfidf_vector

# ---------- FUNCTION TO NORMALIZE VECTOR ----------
def normalize_vector(vector):
    norm = math.sqrt(sum(value ** 2 for value in vector.values()))
    if norm == 0:
        return vector
    return {key: value / norm for key, value in vector.items()}

# ---------- GET USER QUERY ----------
query = input("Enter your query (max 5 words): ")

# ---------- CLEAN QUERY ----------
query_words = clean_text(query)[:5]  # limit to 5 words
query_words = [word for word in query_words if word in idf]  # remove words not in dictionary

if not query_words:
    print("No valid query words found in dictionary.")
    exit()

# ---------- BUILD QUERY VECTOR ----------
tf_counts_query = {}
for word in query_words:
    tf_counts_query[word] = tf_counts_query.get(word, 0) + 1

query_vector = {}
for word, count in tf_counts_query.items():
    tf = math.log(1 + count)
    query_vector[word] = tf * idf[word]

query_vector = normalize_vector(query_vector)

# ---------- CALCULATE COSINE SIMILARITY ----------
doc_scores = {}
for doc_name, doc_vector in tfidf_documents.items():
    # build vector for words in query only
    doc_query_vector = {word: doc_vector.get(word, 0) for word in query_vector.keys()}
    doc_query_vector = normalize_vector(doc_query_vector)
    
    # cosine similarity = dot product (since vectors normalized)
    score = sum(doc_query_vector[word] * query_vector[word] for word in query_vector)
    doc_scores[doc_name] = score

# ---------- RANK DOCUMENTS ----------
ranked_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

# ---------- DISPLAY RESULTS ----------
print("\n--- Ranked Documents ---")
for doc_name, score in ranked_docs:
    print(f"{doc_name}: {score:.4f}")
