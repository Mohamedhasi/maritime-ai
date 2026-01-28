
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import datetime
import os
import re

# --- CONFIG ---
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

# Load sensitive credentials from environment variables (SAFE)
SENDER_EMAIL = os.getenv("MAIL_SENDER_EMAIL")
SENDER_PASSWORD = os.getenv("MAIL_APP_PASSWORD")

def send_email_mock(recipient: str, subject: str, body: str):
    """
    Sends a REAL email using Gmail SMTP.
    Uses safe environment variables for credentials.
    """
    if not SENDER_EMAIL or not SENDER_PASSWORD:
        return "ERROR: Email credentials not set. Please set MAIL_SENDER_EMAIL and MAIL_APP_PASSWORD."

    try:
        msg = MIMEMultipart()
        msg["From"] = SENDER_EMAIL
        msg["To"] = recipient
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))

        print(f"\n>>> [EMAIL AGENT] Connecting to Gmail SMTP...")

        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)

        server.sendmail(SENDER_EMAIL, recipient, msg.as_string())
        server.quit()

        print(f">>> [EMAIL AGENT] Email sent successfully to {recipient}\n")
        return f"Success: Email sent to {recipient}"

    except Exception as e:
        print(f"!!! EMAIL ERROR: {e}")
        return f"Failed to send email: {e}"


def save_to_notepad(content: str, filename="mission_notepad.txt"):
    """
    Saves notes or generated checklists into a persistent notepad file.
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = f"""
==============================
DATE: {timestamp}
TYPE: Checklist / Note
==============================
{content}
"""
    try:
        with open(filename, "a", encoding="utf-8") as file:
            file.write(entry)
        return f"Success: Saved to {filename}"

    except Exception as e:
        return f"Error saving to notepad: {str(e)}"
