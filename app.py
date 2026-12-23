import gradio as gr
import numpy as np
import soundfile as sf
import threading
from kokoro import KPipeline

VOICES = ["af_heart", "af_bella", "am_adam", "am_michael", "am_fenrir", "bf_emma", "bm_george"]
lock = threading.Lock()
pipelines = {}

def generate_voice(text: str, voice: str = "am_michael", speed: float = 1.15) -> tuple:
    """Generate a temporary 24 kHz WAV from up to 2000 characters."""
    if not text.strip() or len(text) > 2000:
        raise gr.Error("Text must contain 1–2000 characters.")
    if voice not in VOICES or not 0.7 <= speed <= 1.5:
        raise gr.Error("Unsupported voice or speed.")
    with lock:
        lang = voice[0]
        if lang not in pipelines:
            pipelines[lang] = KPipeline(lang_code=lang, device="cpu", repo_id="hexgrad/Kokoro-82M")
        chunks = [np.asarray(audio, dtype=np.float32) for _, _, audio in pipelines[lang](text, voice=voice, speed=speed)]
    if not chunks:
        raise gr.Error("No audio generated.")
    return 24000, np.concatenate(chunks)

with gr.Blocks(delete_cache=(600, 3600)) as demo:
    gr.Markdown("# Kinetix Voice Engine — Kokoro CPU\nPublic demo. Use non-sensitive text only. Download temporary audio promptly.")
    text = gr.Textbox(label="Narration", max_lines=15)
    voice = gr.Dropdown(VOICES, value="am_michael", label="Voice")
    speed = gr.Slider(0.7, 1.5, value=1.15, step=0.05, label="Speed")
    output = gr.Audio(type="filepath", label="Generated WAV")
    gr.Button("Generate").click(generate_voice, [text, voice, speed], output, api_name="generate_voice", concurrency_limit=1)
if __name__ == "__main__":
    demo.queue(max_size=8).launch(server_name="0.0.0.0", mcp_server=True)
