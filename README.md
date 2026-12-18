# SATYA SCAN

### AI-Powered Fake News Detection and Verification Platform

SATYA SCAN is a web-based news verification platform designed to help users assess the credibility of news, online claims, and shared media. It combines AI-assisted analysis with fact-check references and available supporting evidence to provide a clear assessment of submitted content.

The platform is designed to make information verification more accessible and encourage users to examine evidence before accepting or sharing a claim.

---

## Overview

Misinformation can spread rapidly through websites, social media, messaging platforms, images, and audio recordings. SATYA SCAN brings several verification capabilities together in one interface, helping users examine potentially misleading information and understand the evidence associated with it.

The platform analyses submitted content and presents an assessment using the available information. Its result should be treated as an aid to verification rather than an absolute guarantee of truth.

## Key Features

- **Text Verification:** Submit a news statement, headline, or claim for analysis.
- **URL Verification:** Provide a webpage link to extract and examine its relevant content.
- **Screenshot Verification:** Submit a screenshot containing a claim or news item for analysis.
- **Voice and Audio Input:** Use audio input to support the verification process.
- **AI-Assisted Claim Analysis:** Examine claims and supporting context using an AI model.
- **Fact-Check References:** Retrieve relevant fact-check information where available through the connected fact-check service.
- **News Updates:** View news content gathered from available RSS feeds and publisher sources.
- **Search:** Find news and related information within the platform.
- **Archive:** Review previously processed verification records where archive functionality is available.
- **Developer Information:** View project and developer acknowledgements.

## Verification Process

SATYA SCAN follows a multi-stage verification workflow:

1. **Input:** The user submits text, a webpage URL, a screenshot, or audio.
2. **Content Extraction:** Relevant text is extracted from the submitted material. Audio may be transcribed for analysis.
3. **Claim Analysis:** The extracted claim and its context are examined using AI-assisted analysis.
4. **Fact-Check Search:** Relevant fact-check references are retrieved when available.
5. **Evidence Assessment:** The available information is considered to identify supporting, contradicting, or insufficient evidence.
6. **Result Presentation:** The platform displays an assessment and an explanation to help the user understand the result.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python |
| Web Application | Streamlit |
| AI-Assisted Analysis | Google Gemini API |
| Fact-Check Information | Google Fact Check Tools API |
| News Sources | RSS feeds and publisher news feeds |
| Webpage Content Extraction | Trafilatura, Requests |
| Image Processing | Pillow |
| Data and Model Utilities | Joblib, scikit-learn (where applicable) |
| Database / Backend Service | Supabase |
| Source Code Management | Git and GitHub |

## AI Approach

The platform uses an AI model to examine submitted claims and their surrounding context. Depending on the input type, content may first be extracted from a webpage, image, or audio recording. The resulting text is then analysed alongside relevant fact-check information and available evidence.

The system aims to distinguish between:
- **REAL:** The available evidence supports the claim.
- **FAKE:** The available evidence contradicts the claim or indicates that it is misleading.
- **UNVERIFIED:** There is not enough reliable evidence available to reach a confident conclusion.

These labels represent the platform's assessment based on the information available at the time of analysis. They should not be interpreted as a substitute for checking original sources.

## Data Sources

SATYA SCAN can use the following information sources as part of its verification and news-display features:

- Google Fact Check Tools API for relevant fact-check references.
- Google News RSS feeds.
- Publisher RSS feeds, including sources such as BBC, The Hindu, The Indian Express, and The Guardian.
- Content supplied directly by users for verification.

The availability and relevance of results depend on the source, the submitted claim, and the information accessible when a check is performed.

## Results and Evaluation

SATYA SCAN presents a verdict together with an explanation and available supporting information. The quality of an assessment depends on the clarity of the submitted claim, the reliability and freshness of accessible sources, and the amount of corroborating evidence.

The platform is intended to support informed judgement. A result may be inconclusive when trustworthy evidence is unavailable or sources disagree. Users should consult original reporting, primary documents, and multiple reliable sources for important decisions.

## Practical Applications

- Checking suspicious headlines and forwarded messages.
- Reviewing claims found on websites and social media.
- Examining screenshots that contain potentially misleading statements.
- Supporting media-literacy and digital-awareness activities.
- Helping students and general users practise evidence-based information checking.
- Reviewing news claims before sharing them with others.

## Limitations

- Not every claim has an available fact-check or reliable online reference.
- Newly emerging stories may not yet have sufficient independent coverage.
- AI-generated assessments can contain errors or misunderstand context.
- Extracted webpage content may be incomplete or inaccessible.
- A screenshot or audio recording may omit important context.
- The platform's assessment is dependent on the quality and availability of source material.

Users should independently verify important claims and avoid treating an automated result as definitive proof.

## Future Scope

Possible future improvements include:

- Expanding the range of trusted fact-checking and news sources.
- Improving multilingual claim analysis.
- Strengthening image, video, and audio verification capabilities.
- Adding clearer source comparison and evidence visualisation.
- Improving archive organisation and verification history.
- Introducing more detailed evaluation using a documented, labelled dataset.
- Enhancing transparency around source quality, confidence, and uncertainty.

## Acknowledgements

The project makes use of publicly available technologies, APIs, documentation, and news feeds.

**Project Developer:** BIVAN KOLAY  
**Project Credit:** ATRY ACHARYA

## Project Links

- **GitHub Repository:** https://github.com/BIVAN2007/SATYA-SCAN
- **Live Application:** Add the public Streamlit application URL here.

### Related Technologies

- [Streamlit](https://streamlit.io/)
- [Google AI for Developers](https://ai.google.dev/)
- [Google Fact Check Tools API](https://developers.google.com/fact-check/tools/api)
- [Supabase](https://supabase.com/)
- [Trafilatura](https://trafilatura.readthedocs.io/)

---

*SATYA SCAN — Verify information. Examine evidence. Share responsibly.*
