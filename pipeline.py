"""
Semantic Contradiction Detector
Assignment - Part 2
"""

from typing import List, Tuple, Dict, Any
from dataclasses import dataclass
import numpy as np
import re
import ast
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import warnings

warnings.filterwarnings("ignore")

@dataclass
class ContradictionResult:
    has_contradiction: bool
    confidence: float
    contradicting_pairs: List[Tuple[str, str]]
    explanation: str

class SemanticContradictionDetector:
    """
    Detects semantic contradictions within a single document.
    """
    
    def __init__(self, model_name: str = "all-mpnet-base-v2"):
        """
        Initialize the detector with specified model.
        
        Args:
            model_name: Model identifier or path
        """
        self.embedder = SentenceTransformer(model_name)
        self.nli = pipeline(
            "text-classification",
            model="microsoft/deberta-large-mnli"
        )
    
    def preprocess(self, text: str) -> List[str]:
        """
        Preprocess text into analyzable units.
        
        Args:
            text: Raw review text
            
        Returns:
            List of sentences or semantic units
        """
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        sentences = [s for s in sentences if len(s.split()) > 3]
        return sentences
    
    def extract_claims(self, sentences: List[str]) -> List[Dict[str, Any]]:
        """
        Extract factual claims from sentences.
        
        Args:
            sentences: Preprocessed sentences
            
        Returns:
            List of claim dictionaries with metadata
        """
        embeddings = self.embedder.encode(sentences, normalize_embeddings=True)

        claims = []
        for i, sentence in enumerate(sentences):
            claims.append({
                "text": sentence,
                "embedding": embeddings[i],
                "index": i
            })
        return claims

    def polarity_direction_analysis(self, claims: List[Dict]) -> List[Tuple[Dict, Dict, float]]:
        """
        Analyzes claims as a single semantic group and finds pairs that 
        diverge in opposite directions from the document centroid.
        """
        unique_pairs = {}
        
        if len(claims) < 2:
            return []

        analyzer = SentimentIntensityAnalyzer()
        for c in claims:
            c['sentiment_score'] = analyzer.polarity_scores(c['text'])['compound']

        for i in range(len(claims)):
            for j in range(i + 1, len(claims)):
                sim = np.dot(claims[i]["embedding"], claims[j]["embedding"])
                sent_i = claims[i]['sentiment_score']
                sent_j = claims[j]['sentiment_score']

                if sent_i * sent_j < -0.1:
                    pair_key = frozenset([i, j])
                    unique_pairs[pair_key] = (claims[i], claims[j], float(sent_i * sent_j))

        # for i in range(len(claims)):
        #     for j in range(i + 1, len(claims)):
        #         sim = np.dot(claims[i]["embedding"], claims[j]["embedding"])
        #         if sim > 0.5:  
        #             pair_key = frozenset([i, j])
        #             unique_pairs[pair_key] = (claims[i], claims[j], float(sim))

        vectors = np.array([c["embedding"] for c in claims])
        centroid = vectors.mean(axis=0)
        directions = vectors - centroid
        directions = directions / (np.linalg.norm(directions, axis=1, keepdims=True) + 1e-8)

        for i in range(len(claims)):
            for j in range(i + 1, len(claims)):
                cosine_dir = np.dot(directions[i], directions[j])
                if cosine_dir < -0.3: 
                    pair_key = frozenset([i, j])
                    if pair_key not in unique_pairs:
                        unique_pairs[pair_key] = (claims[i], claims[j], float(cosine_dir))

        results = list(unique_pairs.values())
        results.sort(key=lambda x: abs(x[2]), reverse=True)
        
        return results
    
    def check_contradiction(self, claim_a: Dict, claim_b: Dict) -> Tuple[bool, float]:
        """
        Check if two claims contradict each other.
        
        Args:
            claim_a: First claim
            claim_b: Second claim
            
        Returns:
            Tuple of (is_contradiction, confidence)
        """
        premise = claim_a["text"]
        hypothesis = claim_b["text"]

        result1 = self.nli(f"{premise} [SEP] {hypothesis}")[0]
        result2 = self.nli(f"{hypothesis} [SEP] {premise}")[0]

        if result1["label"].lower() == "contradiction" or result2["label"].lower() == "contradiction":
            return True, result1["score"]

        return False, result1["score"]
    
    def analyze(self, text: str) -> ContradictionResult:
        """
        Main analysis pipeline.
        
        Args:
            text: Review text to analyze
            
        Returns:
            ContradictionResult with findings
        """
        sentences = self.preprocess(text)
        if not sentences:
            return ContradictionResult(False, 0.0, [], "No valid sentences found.")

        claims = self.extract_claims(sentences)
        candidate_pairs = self.polarity_direction_analysis(claims)

        contradicting_pairs = []
        max_confidence = 0.0

        for claim_a, claim_b, _ in candidate_pairs:
            is_contradiction, confidence = self.check_contradiction(claim_a, claim_b)
            
            if is_contradiction:
                contradicting_pairs.append((claim_a["text"], claim_b["text"]))
                max_confidence = max(max_confidence, confidence)

        has_contradiction = len(contradicting_pairs) > 0
        explanation = f"Detected {len(contradicting_pairs)} contradiction(s) across {len(sentences)} sentences."

        return ContradictionResult(
            has_contradiction=has_contradiction,
            confidence=max_confidence,
            contradicting_pairs=contradicting_pairs,
            explanation=explanation
        )


def evaluate(detector: SemanticContradictionDetector, 
             test_data: List[Dict]) -> Dict[str, float]:
    """
    Evaluate detector performance.
    
    Args:
        detector: Initialized detector
        test_data: List of test samples with ground truth
        
    Returns:
        Dictionary of metrics (accuracy, precision, recall, f1)
    """
    y_true = []
    y_pred = []

    for record in test_data:
        y_true.append(record["has_contradiction"])
        
        result = detector.analyze(record["text"])
        y_pred.append(result.has_contradiction)

    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)

    accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4)
    }


if __name__ == "__main__":
    detector = SemanticContradictionDetector()
    
    # Load dataset
    with open("dataset.txt", "r") as f:
        dataset = ast.literal_eval(f.read())
    
    # Test a single record
    print(f"\n{'='*60}")
    print("Testing analyze function:")
    print(f"{'='*60}\n")

    test_record_for_analyze = dataset[3]
    print(f"Analyzing text from record ID: {test_record_for_analyze['id']}")
    print(f"Original text: {test_record_for_analyze['text']}\n")

    analysis_result = detector.analyze(test_record_for_analyze["text"])
    print("Analysis Result:")
    print(f"  Has Contradiction: {analysis_result.has_contradiction}")
    print(f"  Confidence: {analysis_result.confidence:.4f}")
    print(f"  Explanation: {analysis_result.explanation}")
    if analysis_result.contradicting_pairs:
        print("  Contradicting Pairs:")
        for i, (claim1, claim2) in enumerate(analysis_result.contradicting_pairs, 1):
            print(f"    Pair {i}:")
            print(f"      Claim 1: {claim1}")
            print(f"      Claim 2: {claim2}")
    else:
        print("  No contradicting pairs found.")

    # Evaluate
    print(f"\n{'='*60}")
    print("Testing evaluate function:")
    print(f"{'='*60}\n")

    metrics = evaluate(detector, dataset)

    print("Evaluation Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric.replace('_', ' ').title()}: {value}")