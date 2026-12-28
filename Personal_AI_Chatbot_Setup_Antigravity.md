# Personal AI Chatbot — Setup Guide

This project will become a chatbot that answers questions about you using your CV.

We will build it gradually with:
- **Python** — the programming language
- **Google Antigravity** — the editor/IDE where you write and run code
- **RAG** — retrieves relevant information from your CV
- **FAISS** — stores and searches document embeddings
- **Groq API** — generates answers with an AI language model
- **Streamlit** — creates the chatbot website

> For now, complete only the setup in this file. We will add the RAG and chatbot libraries in later steps.

---

## Step 1 — Install the required applications

### 1. Install Google Antigravity

1. Download Google Antigravity from its official website.
2. Install it on your Windows computer.
3. Open Antigravity.
4. Choose or create a folder for this project.

### 2. Install Python

Python is separate from Antigravity. The editor helps you write code, while Python runs it.

1. Download Python from [python.org](https://www.python.org/downloads/).
2. Open the installer.
3. On the first installation screen, tick **Add Python to PATH**.
4. Select **Install Now**.
5. When installation finishes, close and reopen Antigravity.

### 3. Check that Python works

1. Open your project in Antigravity.
2. Open its integrated terminal (usually from **Terminal → New Terminal**).
3. Run:

```powershell
python --version
```

You should see a Python version, for example:

```text
Python 3.x.x
```

If the command is not recognised, try:

```powershell
py --version
```

If neither command works, Python may not have been added to PATH. Re-run the Python installer and make sure **Add Python to PATH** is selected.

---

## Step 2 — Create the project folder and file

Create a folder named:

```text
personal_ai_chatbot
```

Open that folder in Antigravity.

In the project Explorer, create a new file named:

```text
app.py
```

Your project should now look like this:

```text
personal_ai_chatbot/
└── app.py
```

---

## Step 3 — Run your first Python program

Open `app.py` and type:

```python
print("Welcome to my Personal AI Chatbot!")
```

Save the file with **Ctrl + S**.

In the integrated terminal, make sure you are inside the `personal_ai_chatbot` folder. Then run:

```powershell
python app.py
```

Expected output:

```text
Welcome to my Personal AI Chatbot!
```

If `python app.py` does not work but `py --version` did work, try:

```powershell
py app.py
```

---

## Step 4 — Create a virtual environment

A virtual environment keeps this project's Python packages separate from packages used by other projects.

In the terminal, run:

```powershell
python -m venv .venv
```

If you use the `py` command instead, run:

```powershell
py -m venv .venv
```

Activate it in the Antigravity PowerShell terminal:

```powershell
.venv\Scripts\Activate.ps1
```

When it is active, you should see `(.venv)` at the beginning of the terminal prompt.

If PowerShell blocks activation, do not change your computer's security settings. You can use the environment's Python directly instead:

```powershell
.venv\Scripts\python.exe --version
```

You can also open a new terminal and try activation again.

---

## Current project structure

After these steps, your folder should look similar to this:

```text
personal_ai_chatbot/
│
├── .venv/
└── app.py
```

The `.venv` folder is created automatically. You do not need to create it manually.

## Setup checklist

- [ ] Google Antigravity is installed.
- [ ] Python is installed.
- [ ] `python --version` or `py --version` displays a version.
- [ ] The `personal_ai_chatbot` folder is open in Antigravity.
- [ ] `app.py` has been created.
- [ ] The first Python program runs successfully.
- [ ] The `.venv` virtual environment has been created.

## What comes next?

Once this setup is working, the next stage is to install the project's Python libraries and create a small program that reads text from your CV PDF.

**Do not upload your CV or put any API keys into the project yet.** We will handle those in the appropriate stages. Keep your future Groq API key private and never commit it to GitHub.
