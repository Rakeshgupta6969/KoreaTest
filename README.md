# Redrob AI Campus Hackathon – Resume Matching Engine

## Explanation of Logic & Implementation Details

### 1. Normalization Logic
The normalization step (Step 1) is designed to clean raw skill strings into a consistent, canonical format to ensure accurate matching. 
- **Splitting and Lowercasing:** The raw input is split by commas to separate individual skills, and each token is converted to lowercase to make the process case-insensitive.
- **Handling Multi-Word Phrases:** To satisfy the requirement of matching "multi-word phrases BEFORE single tokens", the `SKILL_ALIASES` mapping keys are sorted by the number of words (descending) and then by length (descending). This guarantees that a composite phrase like `"natural language processing"` is checked before a single word like `"language"`.
- **Applying Aliases and Discarding Unknown Tokens:** The token is matched against the sorted aliases. If a match is found, it is replaced with its canonical form. If no alias matches, we check if the token is already a known canonical skill (present in `VALID_SKILLS`). If it is not recognized at all, it is discarded.

### 2. TF-IDF Calculations
TF-IDF (Term Frequency-Inverse Document Frequency) transforms the textual skills into meaningful numerical vectors by weighing how important a skill is to a specific resume relative to the entire dataset.
- **Term Frequency (TF):** Since we deduplicate skills in Step 2, each skill appears exactly once per resume. The formula used is exactly as required: `TF(skill, resume) = 1 / total_unique_skills(resume)`.
- **Inverse Document Frequency (IDF):** Calculated as `IDF(skill) = ln(10 / df(skill))`, where `df` is the number of resumes containing the skill, and 10 is the total number of resumes. We use the natural logarithm `math.log()` with no smoothing, as explicitly requested.
- **TF-IDF Vector:** The final value for each skill in the vocabulary is `TF * IDF`. If the skill is not in the resume, the value is `0.0`.

### 3. Cosine Similarity
Cosine Similarity measures the cosine of the angle between two vectors, indicating how similar they are irrespective of their magnitude.
- The formula used is: `Cosine(A, B) = (A · B) / (|A| × |B|)`
- **A** is the TF-IDF vector of the resume.
- **B** is the binary vector of the Job Description (1 if the skill is required, 0 otherwise).
- We compute the dot product of the vectors and divide it by the product of their Euclidean norms (magnitudes). The result ranges from 0.0 (completely dissimilar) to 1.0 (perfectly similar).

### 4. Time Complexity Analysis
Let:
- $N$ = Number of Resumes (10)
- $J$ = Number of Job Descriptions (3)
- $S$ = Maximum number of raw skills per resume/JD
- $V$ = Vocabulary Size (total unique canonical skills across all resumes)

**Step-by-step Complexity:**
1. **Normalization & Deduplication:** Splitting strings and matching aliases takes $O(N \times S \times A)$ where $A$ is the number of aliases. With dictionaries/sets, alias lookup is $O(1)$, so it reduces to $O(N \times S)$.
2. **Vocabulary Construction:** Gathering unique skills across resumes takes $O(N \times S)$ and sorting them takes $O(V \log V)$.
3. **TF-IDF Computation:** Calculating DF takes $O(N \times S)$. Building the TF-IDF vectors takes $O(N \times V)$.
4. **JD Vectorization:** Normalizing JD skills and building vectors takes $O(J \times S + J \times V)$.
5. **Cosine Similarity & Ranking:** Computing similarity between all resumes and JDs takes $O(J \times N \times V)$. Sorting the results for each JD takes $O(J \times N \log N)$.

**Overall Time Complexity:** $O(J \times N \times V + V \log V)$. 
Given the small dataset ($N=10$, $J=3$), the algorithm runs in roughly $O(V)$ time and executes near-instantaneously.

### 5. Edge Cases Handled
- **Empty Skills / Extra Spaces:** The string splitting logic handles trailing/leading spaces and ignores empty tokens resulting from double commas (e.g., `"Python, , ML"`).
- **Zero Division in Cosine Similarity:** If a resume or JD vector consists entirely of zeros (e.g., no matching skills found), the norm will be `0`. The code explicitly checks for `norm_a == 0` or `norm_b == 0` and returns `0.0` to avoid a `ZeroDivisionError`.
- **Zero Document Frequency:** When calculating IDF, we prevent division by zero in `ln(10 / df)` by checking `if count > 0`. (Though theoretically impossible for a skill in the vocabulary to have `df = 0`, it's a safe guard).
- **Tie-Breaking in Ranking:** As required, if candidates have identical cosine similarity scores, the algorithm uses secondary sorting (`x[0]` in Python's `sort`) to sort alphabetically by the candidate's name.

---

### Important Note on Data
Since the specific PDF dataset and `SKILL_ALIASES` mapping were not provided, the script `resume_matching.py` contains placeholder data formatted exactly to spec. **You must replace the `SKILL_ALIASES`, `RESUMES`, and `JDS` dictionaries at the top of the file with the exact data from the hackathon PDF for the final submission.**
