import re

# Step 1: Define trait keywords (expandable)
trait_keywords = {
    "Openness": ["creative", "innovation", "research", "curious", "imaginative", "artistic"],
    "Conscientiousness": ["organized", "responsible", "dedicated", "focused", "productive"],
    "Extraversion": ["team", "communication", "outgoing", "presentation", "leadership"],
    "Agreeableness": ["collaborative", "helpful", "supportive", "empathetic", "cooperative"],
    "Stability": ["calm", "resilient", "adaptable", "stable", "stress-resistant"]
}

# Step 2: Function to analyze resume
def analyze_resume(text):
    text = text.lower()
    scores = {trait: 0 for trait in trait_keywords}

    # Count occurrences of keywords
    for trait, words in trait_keywords.items():
        for word in words:
            scores[trait] += len(re.findall(r"\b" + re.escape(word) + r"\b", text))

    # Normalize scores (0-100 scale)
    max_score = max(scores.values()) if max(scores.values()) > 0 else 1
    for trait in scores:
        scores[trait] = round((scores[trait] / max_score) * 100)

    return scores

# Step 3: Generate natural-language interpretation
def interpret_traits(scores):
    interpretation = []
    if scores["Openness"] > 70:
        interpretation.append("Highly innovative and eager to learn.")
    elif scores["Openness"] > 40:
        interpretation.append("Moderately creative with a learning mindset.")
    else:
        interpretation.append("Practical and grounded thinker.")

    if scores["Conscientiousness"] > 70:
        interpretation.append("Very organized, reliable, and productive.")
    elif scores["Conscientiousness"] > 40:
        interpretation.append("Reasonably focused but can improve consistency.")
    else:
        interpretation.append("More spontaneous than structured.")

    if scores["Extraversion"] > 70:
        interpretation.append("Strong communicator and great in team settings.")
    elif scores["Extraversion"] > 40:
        interpretation.append("Balanced between independence and teamwork.")
    else:
        interpretation.append("Prefers independent and focused work.")

    if scores["Agreeableness"] > 70:
        interpretation.append("Highly cooperative and empathetic.")
    elif scores["Agreeableness"] > 40:
        interpretation.append("Balanced in collaboration and individualism.")
    else:
        interpretation.append("More direct and straightforward in communication.")

    if scores["Stability"] > 70:
        interpretation.append("Very resilient and stress-resistant.")
    elif scores["Stability"] > 40:
        interpretation.append("Generally adaptable with occasional stress.")
    else:
        interpretation.append("May need to work on stress management.")

    return " ".join(interpretation)

# Step 4: Main program
if __name__ == "__main__":
    resume_text = input("Paste your full resume text here:\n")
    scores = analyze_resume(resume_text)
    print("\n📊 Personality Trait Scores (0–100):")
    for trait, score in scores.items():
        print(f"- {trait}: {score}")

    print("\n📝 Personality Interpretation:")
    print(interpret_traits(scores))
