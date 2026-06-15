"""
SHAP Explainer Module
Provides SHAP (SHapley Additive exPlanations) support for model explainability.
Generates SHAP values, summary plots, and feature contribution explanations.
"""

from typing import Dict, List, Tuple, Any
import numpy as np


def get_shap_values_summary(
    model: Any,
    features: List[float],
    feature_names: List[str],
) -> Dict:
    """
    Generates SHAP explanation summary for a single prediction.
    
    This is a simplified version that works without the full SHAP library.
    In production, this would use the actual SHAP library.

    Args:
        model: Trained XGBoost model
        features: Feature vector for prediction
        feature_names: Names of features

    Returns:
        Dictionary with SHAP value information and explanations
    """
    
    # Get model's feature importances as proxy for SHAP base values
    base_feature_importance = model.feature_importances_
    
    # In a full implementation, we would:
    # import shap
    # explainer = shap.TreeExplainer(model)
    # shap_values = explainer.shap_values(features.reshape(1, -1))
    
    # For now, use feature importance as approximation
    feature_contributions = {}
    for i, (name, importance) in enumerate(zip(feature_names, base_feature_importance)):
        # Estimate contribution as importance * feature value
        feature_value = features[i] if i < len(features) else 0
        contribution = importance * (feature_value / (max(feature_value, 1)))
        feature_contributions[name] = {
            "importance": float(importance),
            "value": float(feature_value),
            "contribution": float(contribution),
        }

    # Sort by absolute contribution
    sorted_contributions = sorted(
        feature_contributions.items(),
        key=lambda x: abs(x[1]["contribution"]),
        reverse=True,
    )

    top_features = [name for name, _ in sorted_contributions[:5]]
    
    return {
        "feature_contributions": dict(sorted_contributions),
        "top_contributing_features": top_features,
        "base_importance": list(base_feature_importance),
        "feature_names": feature_names,
    }


def explain_prediction_waterfall(
    model: Any,
    features: List[float],
    feature_names: List[str],
    predicted_class: str,
    confidence: float,
) -> str:
    """
    Generates a text-based waterfall explanation of the prediction.
    
    Shows how each feature contributes to pushing the prediction toward
    the final class.

    Args:
        model: Trained XGBoost model
        features: Feature vector
        feature_names: Feature names
        predicted_class: Predicted class name
        confidence: Prediction confidence

    Returns:
        Formatted text explanation
    """
    
    shap_summary = get_shap_values_summary(model, features, feature_names)
    
    explanation = f"""
**Prediction Waterfall Explanation**

Predicted Class: **{predicted_class}**
Confidence: **{confidence:.1f}%**

**Feature Contributions (Top 5):**

"""
    
    contributions = shap_summary["feature_contributions"]
    sorted_items = sorted(
        contributions.items(),
        key=lambda x: abs(x[1]["contribution"]),
        reverse=True,
    )
    
    for i, (name, data) in enumerate(sorted_items[:5], 1):
        importance = data["importance"]
        value = data["value"]
        contribution = data["contribution"]
        
        # Show direction of contribution
        direction = "↑" if contribution > 0 else "↓"
        
        explanation += f"{i}. {name:25s} {direction} (value: {value:.1f}, importance: {importance:.4f})\n"
    
    explanation += f"""
**Summary:**
The model's prediction was influenced most by the features above.
Higher importance values indicate stronger influence on the outcome.
Feature values are shown alongside their importance scores.
"""
    
    return explanation


def get_top_contributing_features(
    model: Any,
    features: List[float],
    feature_names: List[str],
    top_n: int = 5,
) -> List[Tuple[str, float]]:
    """
    Returns the top N contributing features and their importance scores.

    Args:
        model: Trained model
        features: Feature vector
        feature_names: Feature names
        top_n: Number of top features to return

    Returns:
        List of (feature_name, importance_score) tuples
    """
    
    shap_summary = get_shap_values_summary(model, features, feature_names)
    feature_contributions = shap_summary["feature_contributions"]
    
    sorted_features = sorted(
        [
            (name, data["importance"])
            for name, data in feature_contributions.items()
        ],
        key=lambda x: x[1],
        reverse=True,
    )
    
    return sorted_features[:top_n]


def generate_explainability_report(
    model: Any,
    features: List[float],
    feature_names: List[str],
    predicted_class: str,
    confidence: float,
    failure_type: str = None,
) -> Dict:
    """
    Generates a comprehensive explainability report.

    Args:
        model: Trained model
        features: Feature vector
        feature_names: Feature names
        predicted_class: Predicted class name
        confidence: Prediction confidence
        failure_type: Optional failure type for context

    Returns:
        Dictionary with complete explanation
    """
    
    shap_summary = get_shap_values_summary(model, features, feature_names)
    top_features = get_top_contributing_features(model, features, feature_names, top_n=5)
    waterfall_text = explain_prediction_waterfall(
        model, features, feature_names, predicted_class, confidence
    )
    
    # Generate insights based on top features
    insights = []
    
    top_feature_names = [name for name, _ in top_features]
    
    if "error_count" in top_feature_names:
        insights.append("High error count significantly influenced this prediction")
    
    if "failed_tests" in top_feature_names:
        insights.append("Test failures are a key factor in this failure detection")
    
    if "build_failed" in top_feature_names:
        insights.append("Build process status is critical to this outcome")
    
    if "dependency_error" in top_feature_names:
        insights.append("Dependency issues strongly indicate pipeline failure")
    
    if "timeout" in top_feature_names:
        insights.append("Timeout detection is a significant failure indicator")
    
    if "warning_count" in top_feature_names:
        insights.append("Accumulated warnings suggest underlying issues")
    
    if failure_type:
        insights.append(f"This appears to be a {failure_type} scenario")
    
    if confidence < 60:
        insights.append("Low confidence in this prediction - manual review recommended")
    elif confidence > 85:
        insights.append("High confidence in this prediction")
    
    return {
        "predicted_class": predicted_class,
        "confidence": float(confidence),
        "top_features": top_features,
        "feature_summary": shap_summary,
        "waterfall_explanation": waterfall_text,
        "key_insights": insights,
        "recommendation": f"Review the top contributing features to understand why this prediction was made."
    }


def feature_importance_chart_data(
    model: Any,
    feature_names: List[str],
    top_n: int = 10,
) -> List[Dict]:
    """
    Prepares data for a feature importance chart.

    Args:
        model: Trained model
        feature_names: Feature names
        top_n: Number of top features to include

    Returns:
        List of dicts with feature names and importance scores
    """
    
    importances = model.feature_importances_
    features_importance = sorted(
        zip(feature_names, importances),
        key=lambda x: x[1],
        reverse=True,
    )[:top_n]
    
    return [
        {"feature": name, "importance": float(importance)}
        for name, importance in features_importance
    ]
