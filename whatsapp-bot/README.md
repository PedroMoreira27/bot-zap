# 🤖 WhatsApp AI Bot (LLaMA + RAG)

Bot de WhatsApp com:
- Twilio WhatsApp API
- LLaMA local (llama.cpp)
- RAG com FAISS + SentenceTransformers
- Base de conhecimento em `knowledge.txt`

## 🚀 Funcionalidades
- Responde perguntas automaticamente
- Usa apenas informações autorizadas
- Fallback inteligente
- Comandos:
  - `/ajuda`
  - `/Hacker <idioma>`

## 🧠 Arquitetura
- Flask (Webhook)
- FAISS (busca vetorial)
- LLaMA local (`gguf`)
- Twilio WhatsApp

## ⚙️ Instalação

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
