import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "insect_agentic_app"))

from agents.vision_agent import VisionAgent
from agents.similarity_agent import SimilarityAgent
from agents.confidence_agent import ConfidenceAgent
from agents.decision_agent import DecisionAgent
from agents.explainability_agent import ExplainabilityAgent

# Initialize agents
vision = VisionAgent()
similarity = SimilarityAgent()
confidence = ConfidenceAgent()
decision = DecisionAgent()

# Use a real image path
image_path = r"C:\Users\jinda\Music\AI_PROJECT\insect_dataset\whitefly\bemisiaadultlarvae.jpg"

# Vision prediction
vision_result = vision.predict(image_path)

# Similarity verification
similarity_result = similarity.verify(vision_result["embedding"])

# Confidence evaluation
confidence_result = confidence.evaluate(
    vision_result["confidence"],
    similarity_result["similarity_score"]
)

# Final decision
decision_result = decision.decide(
    vision_result,
    similarity_result,
    confidence_result
)

# Explainability (Grad-CAM)
explain = ExplainabilityAgent(vision.model)
heatmap_path = explain.generate_gradcam(image_path)

# Print results
print("Vision Prediction:", vision_result["class"])
print("Vision Confidence:", round(vision_result["confidence"], 4))
print("Similarity Score:", round(similarity_result["similarity_score"], 4))
print("Confidence Level:", confidence_result["confidence_level"])
print("Final Decision:", decision_result["final_decision"])
print("Status:", decision_result["status"])
print("Grad-CAM saved at:", heatmap_path)
