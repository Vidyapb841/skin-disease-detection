# Skin Disease Detection Platform

End-to-end application that predicts common skin diseases from images and symptom descriptions while offering an AI-powered chatbot for follow-up support. The project combines a Flask backend serving TensorFlow models with a modern React + Vite frontend.

## Table of Contents

- [Repository Layout](#repository-layout)
- [System Architecture](#system-architecture)
- [Backend Service](#backend-service)
- [Frontend Application](#frontend-application)
- [Machine Learning Assets](#machine-learning-assets)
- [Environment Setup](#environment-setup)
	- [Backend](#backend)
	- [Frontend](#frontend)
	- [Chatbot Model (Ollama)](#chatbot-model-ollama)
- [API Reference](#api-reference)
- [Data Flow](#data-flow)
- [Quality & Testing](#quality--testing)
- [Known Gaps & Suggested Improvements](#known-gaps--suggested-improvements)

## Repository Layout

```
Skin-Disease-Detection/
├─ backend/
│  ├─ app.py               # Flask API (predict + chat endpoints)
│  ├─ text_pre.py          # Symptom text preprocessing helper
│  └─ model/               # TensorFlow model weights & encoders (download separately)
├─ frontend/               # React + Vite single-page application
├─ ImageModel.ipynb        # CNN training notebook (ResNet50 transfer learning)
├─ TextModel.ipynb         # NLP classifier training notebook (BiLSTM)
└─ Readme.md               # Project documentation (this file)
```

## System Architecture

- **Frontend**: React SPA built with Vite, Tailwind CSS v4, React Router, Axios, and Lottie animations for UX polish.
- **Backend**: Flask service exposing `/predict` for multimodal inference and `/chat` for chatbot interactions. CORS enabled for cross-origin requests from the frontend.
- **Models**:
	- **Image classifier** (`resnet50_classifier.h5`): Transfer-learned ResNet50 to identify conditions such as Eczema, Skin Cancer, Vitiligo, Acne, and Hyperpigmentation.
	- **Text classifier** (`aih_nlp.h5`): BiLSTM-based model that predicts disease classes from symptom descriptions.
	- **Label encoder** (`label_encoder.pkl`): scikit-learn encoder mapping NLP model outputs back to disease labels.
- **Chatbot**: Requests proxy to a locally running Ollama instance hosting a `medbot` LLM.

## Backend Service

- **Frameworks & Libraries**: Flask, flask-cors, TensorFlow/Keras, Pillow, NumPy, scikit-learn (label encoder), Requests.
- **Model Loading**: `app.py` loads the CNN, NLP model, and label encoder from `backend/model/` at startup.
- **Image Processing**: `process_image` converts uploaded files to RGB, resizes to 224×224, normalizes values, and adds a batch dimension.
- **Text Processing**: `text_pre.txt` uses `tensorflow.keras.preprocessing.text.one_hot` (vocab size 500) and pads sequences to length 8.
- **Prediction Logic**:
	- Evaluate both image and text models.
	- Choose CNN prediction when its confidence ≥ 95%; otherwise fall back to NLP prediction.
	- Return disease name, confidence, and human-readable recommendation string.
- **Chatbot Endpoint**:
	- Accepts JSON payload `{ "message": "..." }`.
	- Forwards prompt to Ollama at `http://localhost:11434/api/generate` with model `medbot`.
	- Returns the model response or error details if the Ollama server is unreachable.

## Frontend Application

- **Project Setup**: Managed via `frontend/package.json`. Key dependencies include React 19, React Router 7, Axios, Lottie, Tailwind CSS 4, and ESLint tooling.
- **Routing**: `App.jsx` defines routes for `/` (landing page), `/predict`, and `/chatbot` wrapped by `BrowserRouter` in `main.jsx`.
- **Primary Pages**:
	- `Home.jsx`: Composes `Hero`, `Work`, `Bot`, and `Footer` sections.
	- `Predict.jsx`: Form allowing users to upload an image and enter descriptive symptoms, then posts to `/predict` endpoint.
	- `ChatBot.jsx`: Chat interface displaying conversation history and sending messages to `/chat`.
- **Styling**: Tailwind utility classes with `index.css` setting dark background. Animations stored under `src/assets/` rendered with Lottie.
- **Api Calls**: Currently reference `http://127.0.0.1:5000/...` directly. Vite proxy configuration also maps `/api` to Flask if you prefer relative URLs.

## Machine Learning Assets

- **ImageModel.ipynb**:
	- Uses `ImageDataGenerator` for augmentation and a validation split.
	- Builds on ResNet50 base with Global Average Pooling + Dropout + Dense softmax head.
	- Includes training with early stopping, learning-rate scheduling, fine-tuning of top layers, and evaluation utilities (confusion matrix, classification report).
	- Expects dataset under a user-specific path (`D:\my notebook\AIH\Skin Dieseas Detection`).
- **TextModel.ipynb**:
	- Loads `clinical_data.csv`, applies label encoding, and tokenizes text using one-hot encoding with vocab size 500.
	- Pads sequences to length 8, builds sequential Embedding + BiLSTM model, and trains for classification.
	- Serializes both the trained model (`aih_nlp.h5`) and label encoder.
- **Model Artifacts**:
	- Not committed to version control. Download from Google Drive per `backend/model/model.txt`:

		```
		https://drive.google.com/drive/folders/1x1Wu0v9n0IvHhGc_AKshzSJw2aOUcA-f?usp=sharing
		```

	- Place `resnet50_classifier.h5`, `aih_nlp.h5`, and `label_encoder.pkl` inside `backend/model/`.

## Environment Setup

### Backend

```powershell
cd "c:\Aditya Files\Projects\Skin Disease Detection\Skin-Disease-Detection\backend"
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install flask flask-cors requests pillow tensorflow scikit-learn
# add any GPU-specific TensorFlow dependencies if required
python app.py
```

The service runs on `http://127.0.0.1:5000`. Ensure the model files are present before starting.

### Frontend

```powershell
cd "c:\Aditya Files\Projects\Skin Disease Detection\Skin-Disease-Detection\frontend"
npm install
npm run dev
```

The Vite dev server defaults to `http://localhost:3000`.

### Chatbot Model (Ollama)

1. Install [Ollama](https://ollama.com/).
2. Pull or create a model named `medbot` (the backend assumes this identifier).
3. Run `ollama serve` to expose the API at `http://localhost:11434`. Adjust `OLLAMA_URL` and payload in `backend/app.py` if your setup differs.

## API Reference

### `POST /predict`

- **Request**: `multipart/form-data`
	- `image` – JPEG/PNG file of the affected skin area (required).
	- `description` – Text description of symptoms (required).
- **Response**: `application/json`
	```json
	{
		"disease": "Acne",
		"confidence": 97.52,
		"recommendation": "Keep skin clean, avoid oily foods, and use prescribed creams."
	}
	```
- **Error Codes**:
	- `400` if image or description is missing.
	- `500` for unexpected runtime errors (logged server-side).

### `POST /chat`

- **Request**: `application/json`
	```json
	{ "message": "What are symptoms of eczema?" }
	```
- **Response**: `application/json`
	```json
	{ "reply": "Eczema often presents with itching, dryness, and inflamed patches..." }
	```
- **Dependencies**: Requires local Ollama server with `medbot` model. Returns `500` with error message if unreachable.

## Data Flow

1. User opens `/predict` and submits an image plus symptom text.
2. Frontend sends a multipart request to Flask.
3. Backend pre-processes inputs and runs both CNN and NLP inference.
4. Confidence threshold decides final disease prediction.
5. JSON response is rendered in the UI with recommendation guidance.
6. For conversational support, `/chat` proxies user questions to the Ollama model and streams the reply back to the UI.

## Quality & Testing

- No automated tests or CI pipelines are currently defined. Recommended next steps:
	- Unit tests for `process_image` and `txt_preprocessing` using pytest.
	- Integration tests hitting `/predict` with sample fixtures (mocking TensorFlow models for speed).
	- Frontend component tests with Vitest/React Testing Library.
	- Linting via `npm run lint`.
- Monitor inference latency and memory usage, especially if deploying on constrained hardware.

## Known Gaps & Suggested Improvements

- Provide automated download or checksum validation for model artifacts.
- Enhance error handling (file size/type validation, TensorFlow exception management, logging).
- Return both image and text confidences for transparency; include more granular recommendations.
- Align frontend API calls with Vite proxy (`/api`) or drive via environment variables.
- Polish UI content (fix typos “Dieseas”, ensure consistent terminology, show loading states during inference/chat).
- Containerize backend (Docker) and add production build instructions for the frontend.
- Parameterize dataset paths inside notebooks and document reproducible training pipelines.

---

For questions or contributions, feel free to open issues or submit pull requests after syncing with the latest main branch.
