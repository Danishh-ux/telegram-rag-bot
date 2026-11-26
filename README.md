# Telegram RAG Bot – Chat with your company documents

A Telegram bot that answers customer questions from your own documents (PDF and CSV) using **retrieval-augmented generation (RAG)**. Built with **LangChain**, a **FAISS** vector index, local **Hugging Face** embeddings and an LLM served by **Groq**.

<p>
  <img src="docs/screenshots/telegram_team_question.png" width="300" alt="Bot answering a question about a team member">
  &nbsp;
  <img src="docs/screenshots/telegram_payment_question.png" width="300" alt="Bot answering a payment question">
</p>

## Features

- **Document ingestion:** drop PDFs or CSVs into `data/`. `ingest.py` splits them into overlapping chunks, embeds them locally with `BAAI/bge-small-en-v1.5` (no API cost), and saves a FAISS index.
- **Grounded answers:** the top 3 relevant chunks are given to the LLM, which is told to answer only from them and to say so when it doesn't know.
- **Follow-up questions:** a history-aware retriever rewrites questions like "which one has unlimited users?" into standalone search queries using the chat history.
- **Memory per chat:** thread-safe history for each Telegram chat (last 10 turns). `/reset` clears it.
- **Reliability:** exponential-backoff retries on rate limits and server errors, friendly error replies, long answers split to fit Telegram's message limit, and automatic reconnects.
- **Tests:** pytest for memory, retries and message splitting.

## How it works

```
data/*.pdf, *.csv ──ingest.py──▶ chunks ──bge-small embeddings──▶ FAISS index
                                                                      │
Telegram message ─▶ rewrite with chat history ─▶ retrieve top 3 ──────┘
                                                      │
                                          Groq LLM answers from context ─▶ reply
```

## Tech stack

Python · LangChain · FAISS · Hugging Face embeddings (sentence-transformers) · Groq API (`openai/gpt-oss-120b` by default) · pyTelegramBotAPI · pytest

## Run it

1. **Create a bot:** message [@BotFather](https://t.me/BotFather) on Telegram, send `/newbot`, and copy the token.
2. **Get a Groq API key** at https://console.groq.com/keys (free tier available).
3. **Install and configure:**

   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env          # add TELEGRAM_BOT_TOKEN and GROQ_API_KEY
   ```

4. **Add documents to `data/`** (a sample `company_faq.pdf` is included), then build the index:

   ```bash
   python ingest.py
   ```

5. **Start the bot** and message it on Telegram:

   ```bash
   python bot.py
   ```

Commands: `/start` shows help, `/reset` clears the conversation.

Run the tests with `pytest`.

## Project structure

```
bot.py           # Telegram handlers
rag_chain.py     # RAG pipeline, chat memory, retry logic
ingest.py        # PDF/CSV -> chunks -> embeddings -> FAISS index
data/            # Your documents (sample FAQ included)
tests/
```
