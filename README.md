# AI-Based Fake News Detector

Gemini extracts the main claim, Google Fact Check Tools finds published fact-checks,
and Gemini judges the claim from those results only. No match means "Unverified".

## Get keys
1. Gemini: create a key at https://aistudio.google.com/apikey
2. Fact Check: in https://console.cloud.google.com enable "Fact Check Tools API", then create an API key.

## Run
    pip install -r requirements.txt
    cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # add your keys
    streamlit run app.py

## Optional ML score
Add news.csv (columns text,label with values fake/real), run `python train.py`,
and pin the printed scikit-learn version. Upload model.pkl with the project.

## Deploy (Streamlit Community Cloud)
1. Push this folder to GitHub (never push secrets.toml).
2. At https://share.streamlit.io create an app from the repo, main file app.py.
3. Paste both keys into the app's Secrets box.

## Limits
English only. Very new stories often have no fact-check yet.
