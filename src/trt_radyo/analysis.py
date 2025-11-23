"""LLM-based analysis of radio transcripts."""

from openai import OpenAI

from .config import LLM_MODEL, OPENROUTER_BASE_URL, OPENROUTER_API_KEY


def ask_openai(transcript, model_name=None):
    """
    Analyze radio transcript to identify music and summarize content.

    Args:
        transcript: Timestamped transcript text with format "start-end: text"
        model_name: LLM model to use (defaults to LLM_MODEL from config)

    Returns:
        str: Analysis in Turkish with music mentions and program summary

    Raises:
        ValueError: If OPEN_ROUTER_KEY is not set
        Exception: If API call fails
    """
    if model_name is None:
        model_name = LLM_MODEL

    if not OPENROUTER_API_KEY:
        raise ValueError("OPEN_ROUTER_KEY environment variable is not set. Please add it to your .env file.")

    prompt = f"""You are analyzing a transcript from a Turkish radio program. The transcript contains timestamps in seconds and text segments.

Your task is to:

1. IDENTIFY MUSIC: Find any mentions of songs, music, or artist names in the transcript
2. FORMAT TIMESTAMPS: Convert timestamps from seconds to "X. Dakika Y. Saniye" format
   - Example: 183 seconds → "3. Dakika 3. Saniye"
   - Example: 65 seconds → "1. Dakika 5. Saniye"
3. SUMMARIZE CONTENT: Provide a summary of non-music content (news, discussions, announcements)

OUTPUT FORMAT:
First, list all music mentions:
## Müzikler
- [Timestamp]: [Song name] - [Artist name]

Then, provide content summary:
## Program Özeti
[Your summary here]

TRANSCRIPT:
{transcript}

Write your entire response in Turkish."""

    try:
        client = OpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=OPENROUTER_API_KEY
        )
        completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system",
                 "content": "You are an expert in analyzing Turkish radio programs, identifying music, and summarizing content."},
                {"role": "user", "content": prompt}
            ]
        )
        return completion.choices[0].message.content
    except Exception as e:
        raise Exception(f"Failed to get response from OpenRouter API: {e}")
