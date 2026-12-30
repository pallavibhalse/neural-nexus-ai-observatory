# Neural Nexus AI Observatory

An interactive neural-network learning lab. Train a small NumPy multilayer perceptron on synthetic datasets, then explore its learning history, network weights, predictions, and decision boundary in a React and TypeScript dashboard.

## What it includes

- A NumPy implementation with manual forward propagation, backpropagation, and gradient descent
- Reproducible XOR, circles, and moons datasets
- A FastAPI service for training, current state, and health
- A Vite frontend at the repository root with network and training visualizations
- Controls for dataset, learning rate, hidden-layer width, and epochs

Training runs synchronously when you press **Train model**, so the browser waits for the selected run to finish. This is an educational demo and is not a production model-serving system. The data is synthetic.

## Requirements

- Python 3.10 or newer
- Node.js 18 or newer

## Run locally on Windows

Open PowerShell in the repository root.

### Start the API

```text
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn backend.main:app --reload
```

The API is available at http://127.0.0.1:8000. Interactive API docs are at http://127.0.0.1:8000/docs.

### Start the dashboard

Open a second PowerShell window in the repository root. The frontend files and package.json are at the root, so run:

```text
npm ci
npm run dev
```

Open the Vite URL, usually http://localhost:5173.

## API routes

- ```GET /api/health``` reports service status.
- ```GET /api/state``` returns the latest training state, or ```{ "trained": false }``` before the first run.
- ```POST /api/train``` trains with a dataset, epoch count, hidden width, learning rate, and seed.

## Project layout

```text
.
├── backend/
│   ├── __init__.py
│   └── main.py
├── src/
│   ├── datasets.py
│   ├── learning_rate_experiment.py
│   └── neural_network.py
├── App.tsx
├── Introduction.tsx
├── main.tsx
├── styles.css
├── index.html
├── package.json
├── package-lock.json
├── requirements.txt
└── vite.config.ts
```

The repository currently has no ```tests/``` directory or committed automated test suite. The README previously described tests that were not present in the repository.
