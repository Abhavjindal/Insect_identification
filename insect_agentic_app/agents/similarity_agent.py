import torch
import pickle
import config
import torch.nn.functional as F


class SimilarityAgent:
    def __init__(self):
        with open(config.EMBEDDINGS_PATH, "rb") as f:
            self.embeddings, self.labels, self.classes = pickle.load(f)

    def verify(self, query_embedding):
        query_embedding = query_embedding.unsqueeze(0)

        similarities = F.cosine_similarity(query_embedding, self.embeddings)

        best_match_idx = torch.argmax(similarities)
        best_similarity = similarities[best_match_idx].item()

        predicted_label = self.labels[best_match_idx].item()
        predicted_class = self.classes[predicted_label]

        return {
            "similar_class": predicted_class,
            "similarity_score": best_similarity
        }
