"""Telegram bot that answers questions from your company documents (RAG)."""
import os
import sys
import time
import traceback

import telebot
from dotenv import load_dotenv

from rag_chain import ChatMemory, build_rag_chain, invoke_with_retry, is_transient, split_text

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not TELEGRAM_BOT_TOKEN or not GROQ_API_KEY:
    sys.exit("[!] Missing TELEGRAM_BOT_TOKEN or GROQ_API_KEY. Copy .env.example to .env and fill them in.")

print("[*] Loading vector store and LLM...")
try:
    rag_chain = build_rag_chain(GROQ_API_KEY)
except Exception as e:
    traceback.print_exc()
    sys.exit(f"[!] Could not load the FAISS index ({e}). Run `python ingest.py` first.")

bot = telebot.TeleBot(TELEGRAM_BOT_TOKEN, parse_mode=None)
memory = ChatMemory()

WELCOME = (
    "Hi! I answer questions using our company documentation.\n\n"
    "Just ask, for example: \"What are your support hours?\"\n"
    "Send /reset to start a new conversation."
)


@bot.message_handler(commands=["start", "help"])
def handle_start(message):
    bot.reply_to(message, WELCOME)


@bot.message_handler(commands=["reset"])
def handle_reset(message):
    memory.reset(message.chat.id)
    bot.reply_to(message, "🔄 Conversation memory cleared.")


@bot.message_handler(content_types=["text"])
def handle_question(message):
    chat_id = message.chat.id
    question = (message.text or "").strip()
    if not question:
        return

    try:
        bot.send_chat_action(chat_id, "typing")
        result = invoke_with_retry(rag_chain, {"input": question, "chat_history": memory.get(chat_id)})
        answer = (result.get("answer") or "").strip() or (
            "Sorry, I couldn't generate a response. Could you rephrase your question?"
        )
        memory.append_turn(chat_id, question, answer)

        for chunk in split_text(answer):
            bot.reply_to(message, chunk)

    except Exception as error:
        print(f"\n[!] Pipeline error for chat {chat_id}:")
        traceback.print_exc()
        reply = (
            "⚠️ The AI service is temporarily overloaded. Please try again in a few seconds."
            if is_transient(error)
            else "⚠️ Something went wrong while searching the documentation."
        )
        try:
            bot.reply_to(message, reply)
        except Exception:
            pass


if __name__ == "__main__":
    print("[==>] Telegram bot is running. Press Ctrl+C to stop.")
    while True:
        try:
            # infinity_polling reconnects on network errors; the loop covers anything else.
            bot.infinity_polling(timeout=30, long_polling_timeout=30)
            break
        except KeyboardInterrupt:
            break
        except Exception:
            traceback.print_exc()
            print("[*] Restarting polling in 5 seconds...")
            time.sleep(5)
