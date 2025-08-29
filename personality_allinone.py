# personality_allinone.py
import os
import re
import sys
import time
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Paths
DATA_PATH = "data/resume_dataset.csv"
MODEL_PATH = "models/personality_model.pkl"
VECTORIZER_PATH = "models/vectorizer.pkl"
TRAITS_PATH = "models/trait_names.pkl"

# Ensure folders exist
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ---------- Helpers ----------
def write_default_dataset(path):
    default = (
        'resume_text,openness,conscientiousness,extraversion,agreeableness,stability\n'
        '"Experienced Python developer with strong problem solving and research skills",1,1,0,0,1\n'
        '"Team player with great communication and leadership qualities",0,1,1,1,1\n'
        '"Creative graphic designer passionate about innovation and originality",1,0,0,1,0\n'
        '"Organized project manager with excellent planning and time management",0,1,0,1,1\n'
        '"Detail-oriented accountant with focus on accuracy and deadlines",0,1,0,0,1\n'
        '"Motivational speaker with excellent social and leadership skills",0,0,1,1,0\n'
        '"Research scholar interested in innovation and abstract thinking",1,0,0,0,0\n'
        '"Calm nurse with strong empathy and ability to handle stress under pressure",0,1,0,1,1\n'
        '"Entrepreneur with innovative ideas and strong leadership qualities",1,0,1,0,0\n'
        '"Supportive HR professional with excellent listening and conflict resolution skills",0,1,0,1,1\n'
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(default)
    print(f"📝 Default dataset created at {path}")

def load_dataset(path):
    try:
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            write_default_dataset(path)
        df = pd.read_csv(path)
        # Validate columns
        if "resume_text" not in df.columns:
            raise pd.errors.EmptyDataError("Missing 'resume_text' column.")
        return df
    except pd.errors.EmptyDataError:
        print("⚠️ Dataset empty or invalid. Writing default dataset...")
        write_default_dataset(path)
        return pd.read_csv(path)
    except Exception as e:
        print("❌ Error reading dataset:", e)
        print("Creating default dataset now.")
        write_default_dataset(path)
        return pd.read_csv(path)

# ---------- File text extraction (optional libs, graceful fallback) ----------
def extract_text_from_file(path):
    path = path.strip('"')
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".txt":
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    if ext == ".docx":
        try:
            import docx
            doc = docx.Document(path)
            return "\n".join(p.text for p in doc.paragraphs if p.text)
        except Exception:
            print("⚠️ python-docx not available or error reading .docx — please paste text or save as .txt")
            raise
    if ext == ".pdf":
        # try pdfplumber, then PyPDF2; if both missing, ask user to paste text
        try:
            import pdfplumber
            text_parts = []
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    t = page.extract_text()
                    if t:
                        text_parts.append(t)
            return "\n".join(text_parts)
        except Exception:
            try:
                from PyPDF2 import PdfReader
                reader = PdfReader(path)
                text_parts = []
                for p in reader.pages:
                    try:
                        txt = p.extract_text()
                        if txt:
                            text_parts.append(txt)
                    except Exception:
                        continue
                return "\n".join(text_parts)
            except Exception:
                print("⚠️ pdfplumber/PyPDF2 not available or error reading PDF — please paste text or save as .txt")
                raise
    # unsupported file type
    raise ValueError("Unsupported file type. Use .txt, .pdf, or .docx (optional).")

# ---------- Train / Load model ----------
def train_and_save_model(df):
    X = df["resume_text"]
    y = df.drop("resume_text", axis=1)
    trait_names = list(y.columns)

    vectorizer = TfidfVectorizer(stop_words="english", max_features=4000)
    X_vec = vectorizer.fit_transform(X.astype(str))

    X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

    model = MultiOutputClassifier(LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)

    try:
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
    except Exception:
        acc = 0.0

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(trait_names, TRAITS_PATH)

    print("🟢 Training completed. Accuracy (on small test):", round(acc, 3))
    print("📂 Model, vectorizer, and trait names saved in 'models/'")
    return model, vectorizer, trait_names

def load_model_and_vectorizer():
    try:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        trait_names = joblib.load(TRAITS_PATH)
        print("✅ Loaded existing model and vectorizer.")
        return model, vectorizer, trait_names
    except Exception as e:
        # The caller should handle training if load fails
        print("ℹ️ Could not load existing model (will train new). Reason:", e)
        return None, None, None

# ---------- Prediction helpers ----------
def get_trait_scores_from_model(model, vectorizer, text, trait_names):
    X_new = vectorizer.transform([text])
    # Try to get probability if supported
    try:
        probas = model.predict_proba(X_new)
        # probas could be a list of arrays (one per output)
        if isinstance(probas, list):
            # Each element shape: (n_samples, n_classes)
            probs = []
            for arr in probas:
                if arr.ndim == 2 and arr.shape[1] >= 2:
                    probs.append(float(arr[0, 1]))
                else:
                    # fallback if single column
                    probs.append(float(arr[0, 0]))
        else:
            # fallback: try to interpret as numpy array
            import numpy as np
            arr = np.array(probas)
            # Try to extract class-1 probs
            if arr.ndim == 3:
                probs = [float(arr[0, i, 1]) for i in range(arr.shape[1])]
            else:
                probs = arr.flatten().tolist()
        # convert to 0-100 integer scores
        scores = [int(round(p * 100)) for p in probs]
        # ensure length matches trait_names
        if len(scores) != len(trait_names):
            preds = model.predict(X_new)[0]
            scores = [int(p * 100) for p in preds]
    except Exception:
        # fallback: use hard predictions
        try:
            preds = model.predict(X_new)[0]
            scores = [int(p * 100) for p in preds]
        except Exception:
            # final fallback: zero for all
            scores = [0] * len(trait_names)
    # Clip 0-100
    scores = [max(0, min(100, s)) for s in scores]
    return dict(zip(trait_names, scores))

# ---------- Interpretation & Suggestions ----------
def interpret_scores(scores):
    lines = []
    # thresholds can be adjusted
    for trait, score in scores.items():
        if score >= 75:
            label = "High"
        elif score >= 40:
            label = "Moderate"
        else:
            label = "Low"
        lines.append(f"{trait}: {score}% ({label})")
    # human summary
    summary_parts = []
    if scores.get("conscientiousness", 0) >= 65:
        summary_parts.append("detail-oriented and highly productive")
    elif scores.get("conscientiousness", 0) >= 40:
        summary_parts.append("reasonably organized and reliable")
    if scores.get("openness", 0) >= 65:
        summary_parts.append("innovative and eager to learn")
    if scores.get("extraversion", 0) >= 65:
        summary_parts.append("outgoing and effective in social/team roles")
    if scores.get("agreeableness", 0) >= 65:
        summary_parts.append("collaborative and empathetic")
    if scores.get("stability", 0) >= 65:
        summary_parts.append("calm and resilient under pressure")
    if not summary_parts:
        summary_parts = ["balanced personality with mixed strengths"]
    # role suggestions
    roles = []
    if scores.get("openness", 0) >= 60 and scores.get("stability", 0) >= 50:
        roles.append("Data Scientist / Research")
    if scores.get("extraversion", 0) >= 60 and scores.get("agreeableness", 0) >= 55:
        roles.append("Sales / HR / Client-Facing Roles")
    if scores.get("conscientiousness", 0) >= 65 and scores.get("openness", 0) < 50:
        roles.append("Accountant / Project Manager / Operations")
    if scores.get("conscientiousness", 0) < 50 and scores.get("openness", 0) >= 60:
        roles.append("Creative roles: Designer / Content Creator")
    if not roles:
        roles = ["Generalist roles or mixed-team contributor"]
    # productivity / learning potential (0-10)
    prod_score = round(((scores.get("conscientiousness",0) * 0.6) + (scores.get("openness",0) * 0.4)) / 10, 1)
    return {
        "trait_lines": lines,
        "summary_sentence": "This candidate appears " + ", ".join(summary_parts) + ".",
        "role_suggestions": roles,
        "productivity_score": prod_score
    }

# ---------- Main flow ----------
def main():
    # Load dataset (or create default)
    df = load_dataset(DATA_PATH)

    # Train or load model
    model, vectorizer, trait_names = load_model_and_vectorizer()
    if model is None or vectorizer is None or trait_names is None:
        print("🔄 Training new model (this may take a short moment)...")
        model, vectorizer, trait_names = train_and_save_model(df)

    # Input: file path or pasted text
    print("\n🔹 Input options:")
    print(" - To analyze a resume file, type the full path to the file (e.g., C:\\\\Users\\\\...\\\\resume.pdf)")
    print(" - Or press Enter to paste the resume/CV text now.")
    choice = input("File path (or press Enter to paste): ").strip()

    text = ""
    if choice:
        try:
            text = extract_text_from_file(choice)
            print("🧾 Resume text extracted from file.")
        except Exception as e:
            print("⚠️ Could not extract from file:", e)
            print("Please paste the resume text instead.")
            text = input("👉 Paste resume text here: ").strip()
    else:
        print("👉 Paste your resume text (paste multiple lines, then press Enter):")
        text = input().strip()

    if not text:
        print("❌ No text provided. Exiting.")
        return

    # Clean whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # Get trait scores
    try:
        scores = get_trait_scores_from_model(model, vectorizer, text, trait_names)
    except Exception as e:
        print("❌ Error during scoring:", e)
        return

    # Print results
    print("\n📊 Predicted Personality Trait Scores:")
    for line in interpret_scores(scores)["trait_lines"]:
        print(" -", line)

    interp = interpret_scores(scores)
    print("\n📝 Personality Summary:")
    print(" ", interp["summary_sentence"])

    print("\n💡 Role suggestions:")
    for r in interp["role_suggestions"]:
        print("  •", r)

    print(f"\n⚡ Productivity / Learning Potential (0-10): {interp['productivity_score']} / 10")

    # Show top keywords from resume (simple heuristic)
    keywords = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    freq = {}
    for w in keywords:
        freq[w] = freq.get(w, 0) + 1
    top = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:10]
    top_words = ", ".join([t[0] for t in top])
    print("\n🔎 Top words from resume (quick view):", top_words)

    # Offer saving a short report
    save = input("\nDo you want to save a text report? (y/N): ").strip().lower()
    if save == "y":
        ts = time.strftime("%Y%m%d_%H%M%S")
        out = f"results_{ts}.txt"
        with open(out, "w", encoding="utf-8") as f:
            f.write("Resume Personality Analysis Report\n")
            f.write("="*40 + "\n\n")
            f.write("Resume Text (preview):\n")
            f.write(text[:2000] + ("\n\n" if len(text) > 2000 else "\n\n"))
            f.write("Trait Scores:\n")
            for line in interp["trait_lines"]:
                f.write(line + "\n")
            f.write("\nPersonality Summary:\n")
            f.write(interp["summary_sentence"] + "\n\n")
            f.write("Role Suggestions:\n")
            for r in interp["role_suggestions"]:
                f.write("- " + r + "\n")
            f.write(f"\nProductivity/Learning score: {interp['productivity_score']}/10\n")
            f.write("\nTop words:\n" + top_words + "\n")
        print(f"✅ Saved report as {out}")

if __name__ == "__main__":
    main()

