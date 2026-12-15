from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
documents=[
    "cricket team wins",
    "football team wins",
    "cricket cricket match"
]

vectorizer =CountVectorizer()

matrix=vectorizer.fit_transform(documents)
print(vectorizer.get_feature_names_out())
print(matrix.toarray())

tfidf = TfidfVectorizer()

tfidf_matrix = tfidf.fit_transform(documents)

print(tfidf.get_feature_names_out())
print(tfidf_matrix.toarray().round(3))


print(type(tfidf_matrix))
print(tfidf_matrix)
print("Shape:", tfidf_matrix.shape)
print("Non-zero elements:", tfidf_matrix.nnz)

rows, columns = tfidf_matrix.shape

total_elements = rows * columns

sparsity = 1 - (tfidf_matrix.nnz / total_elements)

print("Sparsity:", sparsity * 100, "%")