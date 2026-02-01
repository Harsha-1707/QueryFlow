# QueryFlow Run Guide

Follow these steps to get the QueryFlow Intelligence Suite up and running on your local machine.

## 📋 Prerequisites

- Python 3.9+
- A Mistral AI API Key ([Get one here](https://console.mistral.ai/))

## 🚀 Quick Start

### 1. Environment Setup

```powershell
# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\activate
```

### 2. Dependency Installation

```powershell
pip install -r requirements.txt
```

_Note: If requirements.txt is not present, install core packages:_

```powershell
pip install streamlit langchain-mistralai langchain-community langchain-core chromadb sentence-transformers pandas matplotlib nltk rouge-score pymupdf python-dotenv
```

### 3. API Configuration

Create a file named `.env` in the root folder and add your key:

```text
MISTRAL_API_KEY=your_actual_key_here
```

### 4. Launching the App

```powershell
streamlit run app.py
```

## 🎮 How to Use

1. **Initialize Engine**: In the sidebar, select a dataset (HR Policy or AQI).
2. **Click "Re-Initialize Intelligence Engine"**: Wait for the synchronization success message.
3. **Chat**: Type your queries in the chat box at the bottom.
4. **Analyze**: Expand the "Performance Analytics" section to see retrieval and latency metrics.
