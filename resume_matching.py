import math
import re
from collections import defaultdict
import json
import itertools

# =====================================================================
# 🚨 IMPORTANT: REPLACE THE FOLLOWING DATA WITH THE EXACT DATA FROM PDF
# =====================================================================

# EXACT SKILL_ALIASES mapping from the hackathon PDF
SKILL_ALIASES = {
    "machine learning": "machine learning",
    "ml": "machine learning",
    "deep learning": "deep learning",
    "dl": "deep learning",
    "natural language processing": "natural language processing",
    "nlp": "natural language processing",
    "computer vision": "computer vision",
    "cv": "computer vision",
    "javascript": "javascript",
    "js": "javascript",
    "react.js": "react.js",
    "react": "react.js",
    "node.js": "node.js",
    "node": "node.js",
    "python": "python",
    "py": "python",
    "golang": "go",
    "go": "go",
    "kubernetes": "kubernetes",
    "k8s": "kubernetes",
    "amazon web services": "amazon web services",
    "aws": "amazon web services",
    "google cloud platform": "google cloud platform",
    "gcp": "google cloud platform",
    "java": "java",
    "c++": "c++",
    "sql": "sql",
    "nosql": "nosql",
    "docker": "docker",
    "html": "html",
    "css": "css",
    "ui/ux": "ui/ux"
}

# The canonical skills to keep (used for "Discard unknown tokens").
# Any parsed token that is not in this valid set after alias resolution is discarded.
VALID_SKILLS = set(SKILL_ALIASES.values())

# Exact dataset from the PDF (10 resumes)
RESUMES = {
    "Alice": "ml, Python, SQL, data analysis, deep learning, Py",
    "Bob": "JS, React, Node.js, HTML, CSS",
    "Charlie": "Java, C++, AWS, Docker, K8s, golang",
    "David": "NLP, CV, Machine Learning, Python",
    "Eve": "JavaScript, React.js, UI/UX, GCP",
    "Frank": "Go, Kubernetes, AWS, SQL",
    "Grace": "Deep Learning, NLP, Python, C++",
    "Heidi": "Node.js, JS, AWS, SQL, NoSQL",
    "Ivan": "React, JavaScript, HTML, CSS",
    "Judy": "Machine Learning, Python, AWS, Docker"
}

# Exact JD dataset from the PDF (3 Job Descriptions)
JDS = {
    "JD-1": {"company": "Kakao", "role": "ML Engineer", "skills": "Machine Learning, Deep Learning, Python, NLP, CV"},
    "JD-2": {"company": "Naver", "role": "Backend Engineer", "skills": "Java, Go, Python, Node.js, SQL, AWS, Kubernetes"},
    "JD-3": {"company": "Line", "role": "Frontend Engineer", "skills": "JavaScript, React.js, HTML, CSS, UI/UX"}
}

# =====================================================================

def normalize_skills(skill_string):
    """
    STEP 1 — Skill Normalization
    * Split skills using commas
    * Convert to lowercase
    * Match multi-word phrases BEFORE single tokens
    * Apply exact SKILL_ALIASES mapping
    * Discard unknown tokens
    * Return canonical skill names only
    """
    # 1. Split skills using commas & 2. Convert to lowercase
    raw_tokens = [s.strip().lower() for s in skill_string.split(",")]
    
    # To match multi-word phrases BEFORE single tokens, we sort the alias keys
    # by number of words descending, then by length descending.
    sorted_aliases = sorted(SKILL_ALIASES.keys(), key=lambda k: (-len(k.split()), -len(k)))
    
    normalized = []
    
    for token in raw_tokens:
        if not token:
            continue
            
        matched = False
        # 3. Match multi-word phrases BEFORE single tokens
        # 4. Apply exact SKILL_ALIASES mapping
        for alias in sorted_aliases:
            if alias == token:
                canonical = SKILL_ALIASES[alias]
                normalized.append(canonical)
                matched = True
                break
                
        # 5. Discard unknown tokens
        # If the exact token wasn't in aliases, we check if it's already a valid canonical skill
        if not matched:
            if token in VALID_SKILLS:
                normalized.append(token)
            # Else, it's discarded
            
    # 6. Return canonical skill names only
    return normalized

def deduplicate_skills(skills_list):
    """
    STEP 2 — Deduplication
    * Remove duplicate skills from each resume
    * Preserve only unique canonical skills
    """
    unique_skills = []
    seen = set()
    for skill in skills_list:
        if skill not in seen:
            seen.add(skill)
            unique_skills.append(skill)
    return unique_skills

def build_vocabulary(resumes_dict):
    """
    STEP 3 — Vocabulary Construction
    * Create a shared vocabulary ONLY from normalized resumes
    * Sort vocabulary alphabetically
    """
    vocab_set = set()
    for skills in resumes_dict.values():
        for skill in skills:
            vocab_set.add(skill)
            
    # Sort alphabetically
    return sorted(list(vocab_set))

def compute_tfidf(resumes_dict, vocab):
    """
    STEP 4 — TF-IDF Computation
    TF(skill, resume) = 1 / total_unique_skills(resume)
    IDF(skill) = ln(10 / df(skill))  -> using natural logarithm
    TF-IDF = TF * IDF
    """
    total_resumes = 10
    
    # Calculate df (Document Frequency)
    df = {skill: 0 for skill in vocab}
    for skills in resumes_dict.values():
        for skill in skills:
            if skill in df:
                df[skill] += 1
                
    # Calculate IDF
    idf = {}
    for skill, count in df.items():
        if count > 0:
            idf[skill] = math.log(total_resumes / count)
        else:
            idf[skill] = 0.0
            
    # Calculate TF-IDF
    tfidf_vectors = {}
    for name, skills in resumes_dict.items():
        # total_unique_skills(resume)
        N = len(skills)
        vector = []
        for skill in vocab:
            if skill in skills:
                tf = 1.0 / N
                tfidf = tf * idf[skill]
            else:
                tfidf = 0.0
            vector.append(tfidf)
        tfidf_vectors[name] = vector
        
    return tfidf_vectors

def build_jd_vectors(jds_dict, vocab):
    """
    STEP 5 — Build JD Binary Vectors
    * Use the same vocabulary ordering
    * 1 if skill exists, 0 otherwise
    """
    jd_vectors = {}
    for jd_id, jd_info in jds_dict.items():
        # Normalize and deduplicate JD skills
        normalized = normalize_skills(jd_info["skills"])
        unique_skills = deduplicate_skills(normalized)
        
        vector = []
        for skill in vocab:
            if skill in unique_skills:
                vector.append(1)
            else:
                vector.append(0)
        jd_vectors[jd_id] = vector
        
    return jd_vectors

def cosine_similarity(vec_a, vec_b):
    """
    STEP 6 — Cosine Similarity
    Cosine(A, B) = (A · B) / (|A| × |B|)
    """
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    
    if norm_a == 0 or norm_b == 0:
        return 0.0
        
    return dot_product / (norm_a * norm_b)

def rank_candidates(tfidf_vectors, jd_vectors, jds_dict):
    """
    STEP 7 — Ranking
    * Compute similarity between every resume and every JD
    * Return Top 3 candidates per JD
    * Sort descending by score, tie-break alphabetical
    * Round scores to 2 decimal places
    """
    results = {}
    
    # Sort jd_ids to ensure deterministic processing order
    for jd_id in sorted(jd_vectors.keys()):
        jd_vec = jd_vectors[jd_id]
        scores = []
        for name, res_vec in tfidf_vectors.items():
            score = cosine_similarity(res_vec, jd_vec)
            scores.append((name, score))
            
        # Sort by score descending, then by name alphabetically (ascending)
        scores.sort(key=lambda x: (-x[1], x[0]))
        
        # Get top 3 candidates
        top_3 = scores[:3]
        
        # Format the result
        formatted_candidates = []
        for name, score in top_3:
            # Round score to 2 decimal places
            formatted_candidates.append(f"{name}({round(score, 2):.2f})")
            
        company = jds_dict[jd_id]["company"]
        role = jds_dict[jd_id]["role"]
        
        results[jd_id] = {
            "header": f"{jd_id} - {company} ({role})",
            "candidates": ", ".join(formatted_candidates)
        }
        
    return results

def main():
    print("====== INTERMEDIATE DEBUG OUTPUT ======\n")
    
    # STEP 1 & 2: Normalize and Deduplicate Resumes
    processed_resumes = {}
    for name, skill_str in RESUMES.items():
        normalized = normalize_skills(skill_str)
        deduped = deduplicate_skills(normalized)
        processed_resumes[name] = deduped
        
    print("1. Normalized & Deduplicated Resumes:")
    for name, skills in processed_resumes.items():
        print(f"   {name}: {skills}")
        
    # STEP 3: Build Vocabulary
    vocab = build_vocabulary(processed_resumes)
    print(f"\n2. Shared Vocabulary ({len(vocab)} skills):")
    print(f"   {vocab}")
    
    # STEP 4: Compute TF-IDF
    tfidf_vectors = compute_tfidf(processed_resumes, vocab)
    
    # STEP 5: Build JD Binary Vectors
    jd_vectors = build_jd_vectors(JDS, vocab)
    
    # STEP 6 & 7: Cosine Similarity and Ranking
    rankings = rank_candidates(tfidf_vectors, jd_vectors, JDS)
    
    print("\n====== FINAL REQUIRED OUTPUT ======\n")
    # Output format exactly as required
    for jd_id in sorted(JDS.keys()):
        if jd_id in rankings:
            print(rankings[jd_id]["header"])
            print(rankings[jd_id]["candidates"])
            print()

if __name__ == "__main__":
    main()
