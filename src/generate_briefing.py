import json
import os
import smtplib
import sys
import time
from datetime import datetime, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from zoneinfo import ZoneInfo

import feedparser
import requests
from bs4 import BeautifulSoup

ET_TZ = ZoneInfo("America/New_York")
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT_DIR / "docs" / "data" / "briefings.json"

RSS_FEEDS = [
    ("CNBC Economy", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20910258"),
    ("CNBC Markets", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664"),
    ("Yahoo Finance", "https://finance.yahoo.com/news/rssindex"),
    ("MarketWatch Top Stories", "https://feeds.content.dowjones.io/public/rss/mw_topstories"),
    ("Federal Reserve Press Releases", "https://www.federalreserve.gov/feeds/press_all.xml"),
]


def clean_html(raw_html: str) -> str:
    if not raw_html:
        return ""
    return BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)


def fetch_news(max_per_feed: int = 8) -> list[dict]:
    articles = []
    seen_titles = set()

    for source_name, feed_url in RSS_FEEDS:
        try:
            feed_resp = requests.get(
                feed_url,
                timeout=15,
                headers={"User-Agent": "Mozilla/5.0 (compatible; EconomyBriefingBot/1.0)"},
            )
            feed_resp.raise_for_status()
            parsed = feedparser.parse(feed_resp.content)
            for entry in parsed.entries[:max_per_feed]:
                title = (entry.get("title") or "").strip()
                link = (entry.get("link") or "").strip()
                summary = clean_html(entry.get("summary") or entry.get("description") or "")
                published = entry.get("published") or entry.get("updated") or ""

                if not title or not link:
                    continue
                norm_title = title.lower()
                if norm_title in seen_titles:
                    continue
                seen_titles.add(norm_title)

                articles.append(
                    {
                        "source": source_name,
                        "title": title,
                        "url": link,
                        "summary": summary[:400],
                        "published": published,
                    }
                )
        except Exception as exc:
            print(f"Warning: failed to fetch {source_name}: {exc}", file=sys.stderr)

    return articles


def generate_briefing_with_gemini(articles: list[dict], today_str: str) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY environment variable.")

    primary_model = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
    candidate_models = [primary_model]
    if primary_model != "gemini-3.5-flash-lite":
        candidate_models.append("gemini-3.5-flash-lite")

    articles_text = "\n\n".join(
        f"- [{a['source']}] {a['title']}\n  URL: {a['url']}\n  Published: {a['published']}\n  Snippet: {a['summary']}"
        for a in articles[:35]
    )

    prompt = f"""Today's date (America/New_York) is {today_str}.
Below are the latest U.S. economic, Federal Reserve, and financial market news items from RSS feeds:

{articles_text}

Select the THREE biggest news updates that have the largest impact on the American economy and the U.S. stock market.

Return ONLY valid JSON (no markdown code fences) matching this exact schema:
{{
  "headline": "A crisp 6-10 word headline summarizing today's market & economy theme",
  "summary": "A brief summary of what is happening (~150 words, between 135 and 165 words) covering the three biggest news updates and how they relate to the U.S. stock market.",
  "takeaways": [
    {{
      "title": "Short 3-6 word plain-English takeaway title",
      "detail": "1-2 simple, jargon-free sentences explaining what this means in everyday terms for regular people, businesses, or the stock market."
    }},
    {{
      "title": "Short 3-6 word plain-English takeaway title",
      "detail": "1-2 simple, jargon-free sentences explaining what this means in everyday terms for regular people, businesses, or the stock market."
    }},
    {{
      "title": "Short 3-6 word plain-English takeaway title",
      "detail": "1-2 simple, jargon-free sentences explaining what this means in everyday terms for regular people, businesses, or the stock market."
    }}
  ],
  "sources": [
    {{
      "title": "Exact article title or source label",
      "url": "Exact URL from the provided list"
    }}
  ]
}}

Rules:
- Base everything strictly on the provided news items. Do not invent numbers or events.
- Keep the summary around 150 words.
- Write the three takeaways in plain, easy-to-understand everyday English. Avoid dense Wall Street jargon (or briefly explain any technical term in simple words) and focus on the real-world impact on prices, jobs, borrowing costs, or stock prices.
- Include 3 to 5 relevant sources from the provided list.
"""

    last_error: Exception | None = None
    transient_statuses = {429, 500, 502, 503, 504}

    for model in candidate_models:
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        for attempt in range(1, 4):
            try:
                print(f"Calling Gemini model '{model}' (attempt {attempt}/3)...")
                resp = requests.post(
                    endpoint,
                    headers={"x-goog-api-key": api_key},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {
                            "temperature": 0.2,
                            "responseMimeType": "application/json",
                        },
                    },
                    timeout=300,
                )
                if resp.status_code in transient_statuses:
                    print(
                        f"Gemini temporary error ({resp.status_code}) on {model}: {resp.text[:300]}",
                        file=sys.stderr,
                    )
                    last_error = requests.HTTPError(f"{resp.status_code} for {model}", response=resp)
                    if attempt < 3:
                        wait_s = 15 * attempt
                        print(f"Waiting {wait_s}s before retrying {model}...", file=sys.stderr)
                        time.sleep(wait_s)
                    continue

                if not resp.ok:
                    print(f"Gemini API error ({resp.status_code}) on {model}: {resp.text}", file=sys.stderr)
                    resp.raise_for_status()

                payload = resp.json()
                parts = payload["candidates"][0]["content"]["parts"]
                text_parts = [p["text"] for p in parts if "text" in p and not p.get("thought")]
                raw_text = (text_parts[-1] if text_parts else parts[-1]["text"]).strip()
                if raw_text.startswith("```"):  
                    raw_text = raw_text.split("\n", 1)[1]  
                    if raw_text.endswith("```"):
                        raw_text = raw_text.rsplit("```", 1)[0]  
                    raw_text = raw_text.strip()  

                data = json.loads(raw_text)  
                if not data.get("headline") or not data.get("summary") or len(data.get("takeaways", [])) != 3:  
                    raise ValueError(f"Unexpected JSON structure from {model}: {raw_text[:300]}")  

                data["date"] = today_str  
                data["generated_at_utc"] = datetime.now(timezone.utc).isoformat()  
                return data  

            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError, json.JSONDecodeError, KeyError, IndexError, ValueError) as exc:  
                print(f"Attempt {attempt}/3 failed on {model}: {exc}", file=sys.stderr)  
                last_error = exc  
                if attempt < 3:  
                    wait_s = 15 * attempt  
                    print(f"Waiting {wait_s}s before retrying {model}...", file=sys.stderr)  
                    time.sleep(wait_s)  
            except requests.HTTPError as exc:  
                last_error = exc  
                if resp.status_code == 404:  
                    print(f"Model '{model}' not found (404); trying fallback if available.", file=sys.stderr)  
                    break  
                raise  

    raise RuntimeError(f"All Gemini attempts failed. Last error: {last_error}")  


def update_website_data(briefing: dict) -> None:  
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)  
    existing = []  
    if DATA_FILE.exists():  
        try:  
            existing = json.loads(DATA_FILE.read_text(encoding="utf-8"))  
        except Exception:  
            existing = []  

    filtered = [item for item in existing if item.get("date") != briefing["date"]]  
    updated = [briefing] + filtered  
    updated = updated[:90]  

    DATA_FILE.write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")  
    print(f"Updated {DATA_FILE} with briefing for {briefing['date']}.")  


def build_email_html(briefing: dict, site_url: str) -> str:  
    takeaways_html = "".join(  
        f"<li style='margin-bottom:10px;'><strong>{t['title']}:</strong> {t['detail']}</li>"  
        for t in briefing.get("takeaways", [])  
    )  
    sources_html = "".join(  
        f"<li><a href='{s['url']}' style='color:#2563eb;text-decoration:none;'>{s['title']}</a></li>"  
        for s in briefing.get("sources", [])  
    )  
    site_link_html = (  
        f"<p style='margin-top:20px;font-size:13px;color:#64748b;'>View on your dashboard: <a href='{site_url}' style='color:#2563eb;'>{site_url}</a></p>"  
        if site_url  
        else ""  
    )  

    return f"""<!DOCTYPE html>  
<html>  
<body style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#f8fafc;margin:0;padding:24px;color:#0f172a;">  
  <div style="max-width:640px;margin:0 auto;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;padding:28px;">  
    <div style="font-size:12px;text-transform:uppercase;letter-spacing:0.08em;color:#64748b;margin-bottom:6px;">  
      U.S. Economy &amp; Market Briefing &bull; {briefing['date']}  
    </div>  
    <h1 style="font-size:22px;margin:0 0 16px 0;color:#0f172a;">{briefing['headline']}</h1>  
    <h2 style="font-size:15px;margin:18px 0 8px 0;color:#1e293b;">Summary</h2>  
    <p style="font-size:15px;line-height:1.6;margin:0 0 18px 0;color:#334155;">{briefing['summary']}</p>  
    <h2 style="font-size:15px;margin:18px 0 8px 0;color:#1e293b;">Three Key Economic &amp; Market Takeaways</h2>  
    <ol style="padding-left:20px;margin:0 0 18px 0;font-size:15px;line-height:1.55;color:#334155;">  
      {takeaways_html}  
    </ol>  
    <h2 style="font-size:14px;margin:18px 0 6px 0;color:#475569;">Sources</h2>  
    <ul style="padding-left:18px;margin:0;font-size:13px;line-height:1.5;">  
      {sources_html}  
    </ul>  
    {site_link_html}  
  </div>  
</body>  
</html>"""  


def build_email_text(briefing: dict, site_url: str) -> str:  
    lines = [  
        f"U.S. Economy & Market Briefing - {briefing['date']}",  
        briefing["headline"],  
        "",  
        "SUMMARY",  
        briefing["summary"],  
        "",  
        "THREE KEY ECONOMIC & MARKET TAKEAWAYS",  
    ]  
    for idx, t in enumerate(briefing.get("takeaways", []), start=1):  
        lines.append(f"{idx}. {t['title']}: {t['detail']}")  
    lines.append("")  
    lines.append("SOURCES")  
    for s in briefing.get("sources", []):  
        lines.append(f"- {s['title']}: {s['url']}")  
    if site_url:  
        lines.extend(["", f"Dashboard: {site_url}"])  
    return "\n".join(lines)  


def send_gmail(briefing: dict) -> None:  
    gmail_address = os.environ.get("GMAIL_ADDRESS", "").strip()  
    gmail_app_password = os.environ.get("GMAIL_APP_PASSWORD", "").replace(" ", "").strip()  
    recipient = os.environ.get("RECIPIENT_EMAIL", "").strip() or gmail_address  
    site_url = os.environ.get("SITE_URL", "").strip()  

    if not gmail_address or not gmail_app_password:  
        raise RuntimeError("Missing GMAIL_ADDRESS or GMAIL_APP_PASSWORD environment variable.")  

    msg = MIMEMultipart("alternative")  
    msg["Subject"] = f"U.S. Economy Briefing ({briefing['date']}): {briefing['headline']}"  
    msg["From"] = gmail_address  
    msg["To"] = recipient  

    msg.attach(MIMEText(build_email_text(briefing, site_url), "plain", "utf-8"))  
    msg.attach(MIMEText(build_email_html(briefing, site_url), "html", "utf-8"))  

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:  
        server.login(gmail_address, gmail_app_password)  
        server.sendmail(gmail_address, [r.strip() for r in recipient.split(",")], msg.as_string())  

    print(f"Sent daily briefing email to {recipient}.")  


def main() -> None:  
    dry_run = "--dry-run" in sys.argv or os.environ.get("DRY_RUN", "").lower() == "true"  
    today_et = datetime.now(ET_TZ).strftime("%Y-%m-%d")  

    print(f"Fetching news for {today_et}...")  
    articles = fetch_news()  
    if not articles:  
        raise RuntimeError("No news articles could be fetched from RSS feeds.")  
    print(f"Fetched {len(articles)} unique articles.")  

    briefing = generate_briefing_with_gemini(articles, today_et)  
    update_website_data(briefing)  

    if dry_run:  
        print("DRY_RUN enabled; skipping email send.")  
    else:  
        send_gmail(briefing)  


if __name__ == "__main__":  
    main()  
