class ConfidenceAgent:
    def evaluate(self, vision_confidence, similarity_score):
        if vision_confidence > 0.90 and similarity_score > 0.90:
            level = "HIGH"
        elif vision_confidence > 0.70 and similarity_score > 0.70:
            level = "MEDIUM"
        else:
            level = "LOW"

        return {
            "confidence_level": level
        }
