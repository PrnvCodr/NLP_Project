# Presentation Preparation: Anticipated Q&A

Here is a list of potential questions your professor might ask during your presentation, categorized by evaluation criteria, along with strong, confident answers.

## Part 1: Survey & Methodology Questions

**Q1: Why did you choose the Universal Dependencies (UD) framework instead of a standard POS tagger like NLTK or SpaCy?**
> **Answer:** "Standard taggers use language-specific tagsets. I used Universal Dependencies because it provides a cross-linguistically consistent annotation scheme. A noun acting as a subject is tagged exactly the same way in English, German, and French. This allowed me to build a single mining pipeline that can analyze any language."

**Q2: What is "Pointwise Mutual Information" (PMI) and why did you use it instead of just counting frequencies?**
> **Answer:** "Frequency alone can be misleading. PMI calculates statistical binding. It compares how often two tags appear together versus how often they appear independently. High PMI proves that a sequence is an actual grammatical rule, not just a random coincidence of high-frequency words."

## Part 2: Implementation Questions

**Q3: Universal Dependency trees are recursive and complex. How did you process them efficiently?**
> **Answer:** "I utilized the `conllu` Python library to parse the raw text files into highly searchable Python dictionaries with 7 specific keys (id, form, lemma, upos, feats, head, deprel). This structured data allowed my extraction engine to iterate over millions of words in milliseconds."

**Q4: You mentioned the FP-Growth Algorithm. What does it do in your pipeline?**
> **Answer:** "FP-Growth is traditionally used for market basket analysis. I repurposed it to find Association Rules in Morphological Features. It proved mathematically, via Support and Confidence thresholds, that specific linguistic attributes (like Accusative Case and Masculine Gender) frequently occur together."

## Part 3: Analysis Questions

**Q5: In your cross-lingual analysis, how did you mathematically prove typological similarity between English, German, and French?**
> **Answer:** "I extracted the top 100 most frequent syntactic patterns from each language. Then, I applied the Jaccard Similarity index. This generated a matrix proving, for example, that German and French shared a higher Jaccard similarity score structurally than English and German."

## Part 4: Innovation Questions

**Q7: Your Pattern-Based ML Classifier is interesting. How exactly did you convert grammar into numbers?**
> **Answer:** "I built an array based entirely on grammatical associations. For every sentence, the script outputs a binary feature vector indicating whether the sentence possessed specific syntax rules. I then fed that structural array into a standard Logistic Regression model."

**Q8: Why did you choose to build a Flask dashboard instead of just submitting a Jupyter Notebook?**
> **Answer:** "Data science shouldn't live only in the terminal. I built the Flask Web App to bridge the gap between computational linguistics and human-computer interaction. Dependency networks are famously hard to read as raw text; the dashboard makes these findings visually accessible."
