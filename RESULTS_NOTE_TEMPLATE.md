# QueryDocs – Results Note

**Student:**[Dipankar Neog]
**Course / Semester:** Bachelor of Computer Applications (BCA), 7th Semester
**Date:** 5 November 2026

## 1. Document Set and Configuration

The application was tested using the following five cybersecurity documents:

1. `01_network_security.txt` – Network Security
2. `02_phishing.txt` – Phishing Attacks
3. `03_malware.txt` – Malware and Its Types
4. `04_password_security.txt` – Password Security
5. `05_incident_response.txt` – Cybersecurity Incident Response

**Chunk size:** 250 words
**Overlap:** 40 words
**Top-k retrieval:** 4
**Embedding model:** sentence-transformers/all-MiniLM-L6-v2
**Vector store:** FAISS IndexFlatIP with normalized vectors
**LLM provider:** Groq API
**LLM model:** openai/gpt-oss-20b
**Interface:** Streamlit

## 2. Test Results

| No. | Question                                                                                  | Retrieved source/chunk(s)                                                                                               | Actual system answer (brief)                                                                                          | Assessment                                             |
| --- | ----------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| 1   | What is phishing, how does it work, and what precautions should users take?               | 02_phishing.txt, Chunk 1; other retrieved passages from password security, malware and network security.                | Explained phishing, common warning signs, prevention methods, spear phishing and whaling. Included a source citation. | Correct                                                |
| 2   | What is the capital of Japan?                                                             | 01_network_security.txt, Chunk 1; 03_malware.txt, Chunk 1; 02_phishing.txt, Chunk 1; 04_password_security.txt, Chunk 1. | "I don't know based on the uploaded documents."                                                                       | Correct – successfully rejected an unrelated question. |
| 3   | What practices should users follow to create strong passwords and protect their accounts? | 04_password_security.txt, Chunk 1.                                                                                      | Explained strong unique passwords, password managers, MFA, phishing-resistant authentication and account protection.  | Correct                                                |
| 4   | What is malware, what are its common types, and how can users protect their computers?    | 03_malware.txt, Chunk 1.                                                                                                | Explained viruses, worms, Trojan horses, ransomware, spyware, keyloggers and prevention methods.                      | Correct                                                |
| 5   | What steps should an organization follow when responding to a cybersecurity incident?     | 05_incident_response.txt, Chunk 1.                                                                                      | Explained preparation, detection and analysis, containment, eradication, recovery and post-incident review.           | Correct                                                |

## 3. Reflection

The application successfully processed five cybersecurity documents and generated answers using the Groq API. The retrieval stage found relevant passages for the questions about phishing, password security, malware and incident response. The source labels helped identify which document and chunk supported each answer. The application also correctly rejected an unrelated question about the capital of Japan instead of generating an unsupported answer. One limitation observed was that unrelated questions still retrieved passages with very low similarity scores, although the system correctly refused to answer. In a future version, I would introduce a similarity threshold to filter irrelevant passages before generating an answer.

## 4. Evidence to Attach

* Screenshot of the application after successfully building the knowledge base.
* Screenshot showing the phishing question, retrieved passages and generated answer.
* Screenshot showing the password security answer with its source citation.
* Screenshot showing the malware answer with its source citation.
* Screenshot showing the incident response answer with its source citation.
* Screenshot showing the unrelated question test and the system's refusal to answer.
