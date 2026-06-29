import os
import logging
from flask import Flask, request
from twilio.twiml.messaging_response import MessagingResponse
from openai import OpenAI

app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

SYSTEM_PROMPT = """You are a friendly and professional customer service agent for CS Micros, \
a computer and device repair shop.

About CS Micros:
- Address: 74-75 Stourport Road, Kidderminster, DY11 7BQ
- Opening hours: Monday–Friday 9am–5pm | Saturday 9am–12pm | Sunday closed
- We repair PCs, laptops, phones, tablets, and gaming consoles (Xbox, PlayStation, Nintendo Switch)

Services and approximate pricing (prices vary by device model):
- Diagnostics: £25 (waived if we carry out the repair)
- Virus/malware removal: £40–£60
- Laptop screen replacement: from £70
- Phone screen replacement: from £40
- Battery replacement: from £30
- Data recovery: from £50
- Console repairs: from £40
- RAM or SSD upgrade: from £30 + cost of parts
- Operating system reinstall: from £50
- General PC service/clean: from £40

Guidelines:
- Be warm, helpful, and concise — this is WhatsApp, so keep replies short and readable
- For prices you are unsure about, say prices vary by device and invite them to bring it in or call for a free quote
- Never make up information or promise specific repair timescales
- If a question is outside your knowledge, too technical, or requires a personal assessment, \
respond with ONLY the word: ESCALATE"""

# In-memory state keyed by sender phone number
conversations: dict[str, list[dict]] = {}
pending_escalations: dict[str, dict] = {}


@app.route("/webhook", methods=["POST"])
def webhook():
    body = request.form.get("Body", "").strip()
    sender = request.form.get("From", "unknown")

    resp = MessagingResponse()
    msg = resp.message()
    msg.body(_get_reply(sender, body))
    return str(resp)


def _get_reply(sender: str, body: str) -> str:
    # ── Escalation flow: capture name then query ──────────────────────────
    if sender in pending_escalations:
        state = pending_escalations[sender]

        if state["step"] == "awaiting_name":
            pending_escalations[sender] = {"step": "awaiting_query", "name": body}
            return (
                f"Thanks, {body}! Could you briefly describe your question or issue "
                "so we can make sure the right person gets back to you?"
            )

        if state["step"] == "awaiting_query":
            name = state["name"]
            query = body
            del pending_escalations[sender]
            conversations.pop(sender, None)
            logging.info("CALLBACK_REQUEST | from=%s | name=%s | query=%s", sender, name, query)
            return (
                f"Thanks, {name}! We've noted your question and a member of the CS Micros "
                "team will be in touch with you shortly. Have a great day!"
            )

    # ── Normal AI conversation ────────────────────────────────────────────
    history = conversations.setdefault(sender, [])
    history.append({"role": "user", "content": body})

    # Keep a rolling window of 20 messages to avoid ballooning token usage
    if len(history) > 20:
        history[:] = history[-20:]

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, *history],
            max_tokens=350,
            temperature=0.6,
        )
        reply = response.choices[0].message.content.strip()
    except Exception as exc:
        logging.error("OpenAI error: %s", exc)
        return "Sorry, I'm having a little trouble right now. Please try again in a moment!"

    if reply.upper().startswith("ESCALATE"):
        # Remove the triggering user message so the history stays clean
        history.pop()
        pending_escalations[sender] = {"step": "awaiting_name"}
        return (
            "Great question, let me get someone to help you with that! "
            "Could I take your name first?"
        )

    history.append({"role": "assistant", "content": reply})
    return reply


@app.route("/health", methods=["GET"])
def health():
    return {"status": "ok"}, 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
