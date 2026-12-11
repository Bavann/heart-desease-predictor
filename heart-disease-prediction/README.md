# Heart Disease Prediction — Week 4 ML Capstone

A beginner-friendly machine-learning classification project based on the **Cleveland subset of the UCI Heart Disease dataset**. It demonstrates data cleaning, preprocessing, feature scaling, Logistic Regression, Decision Tree, evaluation metrics, a confusion matrix, an ROC curve, and a Streamlit interface.

> **Important:** This project is for education and demonstration only. It is not a medical device, does not provide a diagnosis, and must not be used to make healthcare decisions.

## Project features

- Loads the UCI Cleveland dataset automatically on first run.
- Converts the original target values into a binary label: `0` = original target 0; `1` = original target 1–4.
- Handles missing values with median/mode imputation.
- Scales numerical features and one-hot encodes categorical features.
- Trains Logistic Regression and Decision Tree models.
- Reports accuracy, precision, recall, F1-score and ROC-AUC.
- Displays a confusion matrix and ROC curve.
- Provides an interactive Streamlit demonstration form.

## Folder structure

```text
heart-disease-prediction/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── data/
│   └── README.md
├── models/
│   └── .gitkeep
└── src/
    ├── __init__.py
    ├── data_loader.py
    └── ml_pipeline.py
```

## 1. Requirements

- Python 3.10 or newer
- VS Code
- Internet connection for the first dataset download

## 2. Open in VS Code

Extract the ZIP file. In VS Code, choose **File → Open Folder** and select `heart-disease-prediction`.

Open the VS Code terminal (**Terminal → New Terminal**).

## 3. Create and activate a virtual environment

### Windows PowerShell

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

## 4. Install libraries

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Train both models

```bash
python train.py
```

The trained model files and metric summary will be saved in `models/`. This step is optional for launching the web app because the app trains the selected model when it runs.

## 6. Run the Streamlit application

```bash
python -m streamlit run app.py
```

Streamlit will show a local URL, normally `http://localhost:8501`. Open it in your browser.

## 7. Publish to GitHub

Create a **public** GitHub repository, for example `heart-disease-prediction`.

In the VS Code terminal, run:

```bash
git init
git add .
git commit -m "Add heart disease prediction capstone project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/heart-disease-prediction.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username. If Git says a remote already exists, inspect it with `git remote -v` rather than adding a second remote.

Do not upload `.venv/`, secrets, or personal data. The `.gitignore` file excludes common local environment files.

## 8. Deploy free on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io/ using GitHub.
2. Select **Create app**.
3. Choose your `heart-disease-prediction` repository and `main` branch.
4. Set the main file path to `app.py`.
5. Select **Deploy**.

Streamlit Community Cloud installs dependencies from `requirements.txt`. The app downloads the public UCI dataset when it first needs it, so the deployment needs internet access.

## Dataset source

UCI Machine Learning Repository, Heart Disease dataset:
https://archive.ics.uci.edu/dataset/45/heart+disease

The code downloads the Cleveland processed data file from the UCI archive. If the remote file is unavailable, check the UCI dataset page for access details.

## Feature reference

| Feature | Description |
|---|---|
| age | Age in years |
| sex | Dataset-coded sex |
| cp | Chest pain type |
| trestbps | Resting blood pressure |
| chol | Serum cholesterol |
| fbs | Fasting blood sugar indicator |
| restecg | Resting ECG result |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina |
| oldpeak | ST depression |
| slope | Slope of peak exercise ST segment |
| ca | Number of major vessels |
| thal | Thal dataset code |
| target | Binary outcome derived from original target |

Categorical values retain the dataset's numeric codes; they are not human-readable clinical categories in this app.

## Evaluation notes

The project uses a stratified 80/20 train-test split with a fixed random seed (42) so the demonstration is repeatable. Metrics describe performance on this one held-out split only; they are not proof of clinical usefulness or performance on other populations.

## Suggested presentation

1. Problem statement and objective
2. Dataset and feature description
3. Data cleaning and missing-value handling
4. Feature scaling and categorical encoding
5. Logistic Regression and Decision Tree
6. Evaluation: accuracy, precision, recall and F1-score
7. Confusion matrix and ROC curve
8. Limitations, ethical considerations and conclusion

## License

This project is provided for learning and academic demonstration. Check the UCI dataset terms and attribution requirements before redistributing dataset copies.
