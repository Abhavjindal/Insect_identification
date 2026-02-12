class DecisionAgent:
    def decide(self, vision_result, similarity_result, confidence_result):
        if confidence_result["confidence_level"] == "LOW":
            return {
                "final_decision": "Uncertain prediction. Please upload clearer image.",
                "status": "REVIEW_REQUIRED"
            }

        if vision_result["class"] != similarity_result["similar_class"]:
            return {
                "final_decision": "Conflict detected between classifier and similarity verification.",
                "status": "CONFLICT"
            }

        return {
            "final_decision": vision_result["class"],
            "status": "CONFIRMED"
        }
