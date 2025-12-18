import os
import json
import threading
from flask import Flask, request
from twilio.rest import Client
from twilio.twiml.messaging_response import MessagingResponse
from retriever import Retriever, synthesize_with_local_llm, fallback_template
from dotenv import load_dotenv

load_dotenv()

PORT = int(os.getenv("PORT", 5000))
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_WHATSAPP_FROM = os.getenv("TWILIO_WHATSAPP_FROM")

client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

app = Flask(__name__)
retriever = Retriever()


# ===============================
# BACKGROUND PROCESS
# ===============================
def process_message_async(sender, body):
    print("🧠 Processando IA em background...")

    hits = retriever.query(body)
    context = "\n\n".join(h["text"] for h in hits)

    prompt = f"""
Use SOMENTE as informações abaixo.

INFORMAÇÕES:
{context}

PERGUNTA:
{body}

Responda de forma curta e direta.
"""

    answer = synthesize_with_local_llm(prompt)

    if not answer:
        answer = fallback_template(body, hits)

    # LIMITE TWILIO
    answer = answer[:1500]

    print("✅ Resposta final:", answer)

    client.messages.create(
        from_=TWILIO_WHATSAPP_FROM,
        to=sender,
        body=answer
    )


# ===============================
# WEBHOOK
# ===============================
@app.route("/webhook", methods=["POST"])
def webhook():
    data = request.form or {}
    sender = data.get("From")
    body = (data.get("Body") or "").strip()

    print("📩 Webhook chamado")
    print("➡️ From:", sender)
    print("➡️ Body:", body)

    if not sender or not body:
        return "OK", 200

    if body.lower() == "/ajuda":
        resp = MessagingResponse()
        resp.message(
            "🤖 Bot de Atendimento\n\n"
            "Envie sua pergunta normalmente.\n"
            "Exemplo: Qual é o horário de atendimento?"
        )
        return str(resp)

    # responde rápido ao Twilio
    threading.Thread(
        target=process_message_async,
        args=(sender, body),
        daemon=True
    ).start()

    return "OK", 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, debug=True)
