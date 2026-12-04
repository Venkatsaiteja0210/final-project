def generate_study_plan(predicted_score, target_score, studytime):
    """Return study recommendations based on a student's scores and study time."""

    if not 1 <= studytime <= 4:
        raise ValueError("studytime must be between 1 and 4.")

    recommendations = []
    score_gap = target_score - predicted_score

    # General recommendations
    recommendations.append("Revise your class notes regularly.")
    recommendations.append("Practice previous examination questions.")
    recommendations.append("Take short breaks between study sessions.") 

    # Study time recommendations
    if studytime == 1:
        recommendations.append(
            "Try building a consistent weekly study routine."
        )
    elif studytime == 2:
        recommendations.append(
            "Use focused study sessions to strengthen your understanding."
        )
    elif studytime == 3:
        recommendations.append(
            "Continue your study routine and practise difficult topics."
        )
    else:  # studytime == 4
        recommendations.append(
            "Balance your study schedule with sufficient rest."
        )

    # Score-based recommendations
    if score_gap > 5:
        recommendations.append(
            "Focus on fundamental concepts before attempting advanced questions."
        )
        recommendations.append(
            "Divide difficult subjects into smaller learning goals."
        )
    elif score_gap > 0:
        recommendations.append(
            "Concentrate on topics where you need additional practice."
        )
    else:
        recommendations.append(
            "Continue revising and test your knowledge with mock examinations."
        )

    return recommendations
