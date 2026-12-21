"""Build the short narrated explainer for the SO-101 sim demo (Kokoro voiceover + captions).

Needs: pip install kokoro-onnx soundfile, and the Kokoro-82M ONNX files (kokoro-v1.0.onnx, voices-v1.0.bin)
from the kokoro-onnx project's "model-files-v1.0" release, placed in ./kokoro/.
Uses out/demos.mp4 and out/policy_vision.mp4 from make_demo_video.py and evaluate.py.

    python make_explainer_video.py media/robot_arm_explainer.mp4
"""
import subprocess, sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
OUT = HERE / "build"; OUT.mkdir(exist_ok=True)
SRC = HERE / "out"
W, H, FPS = 1280, 720, 25
GREEN, LIME, CORAL, WHITE, INK = (0, 70, 60), (230, 245, 200), (255, 111, 89), (255, 255, 255), (16, 32, 28)
F = "/usr/share/fonts/opentype/inter/"  # Inter font files; change for your system
def font(w, s): return ImageFont.truetype(F + {"b": "InterDisplay-Bold.otf", "m": "InterDisplay-Medium.otf", "r": "Inter-Regular.otf"}[w], s)

SCENES = [
    dict(kind="title", step="", head="Can AI copy a physical action?",
         sub="A robot arm that learned a new task just by watching",
         say="Can AI learn to copy a physical action? Here is a robot arm that learned a new task, just by watching."),
    dict(kind="clip", src="demos.mp4", start=0, speed=1.3, min_dur=11, step="Step 1", head="Show it the task",
         sub="50 short demos:\npick up the red cube,\nput it on the green pad",
         say="First, we showed it the task fifty times. Pick up the red cube, and put it on the green pad. Each demo takes about eight seconds."),
    dict(kind="card", step="Step 2", head="It learns from the 50 demos",
         sub="Under an hour of training\non an ordinary computer.\nNo GPU, no robot needed.",
         say="Next, an AI model studied those fifty demos. Training took under an hour on an ordinary computer, with no special hardware."),
    dict(kind="clip", src="policy_vision.mp4", start=0, speed=1.6, min_dur=19, step="Step 3", head="Now it does it alone",
         sub="The cube starts somewhere\nnew every time.\nIt only uses its 2 cameras.",
         say="Now it works on its own. Every time, the cube starts in a new spot it never saw during training. The arm only uses its two cameras and the feel of its own joints."),
    dict(kind="bars", step="Result", head="45 out of 50 placed correctly",
         sub="More demos, better results",
         say="It placed the cube correctly forty five times out of fifty. More demos clearly help. With ten demos it worked about four times in ten. With twenty five, about three in four. With fifty, nine in ten."),
    dict(kind="card", step="Why it matters", head="The same code runs on a real arm",
         sub="This is a simulated SO-101, an open-source\narm with real-world kits around $100 in parts.\nOn the real arm, a person records the demos\nby moving a second arm by hand.",
         say="The robot is a simulated version of the S O one-oh-one, an open-source arm with kits around a hundred dollars in parts. The same code works on the real arm. A person records the demos by guiding a second arm by hand."),
    dict(kind="takeaways", step="Key takeaways", head="Watch, then copy",
         items=["Shown a task 50 times, it copies it 9 times in 10", "Trained in under an hour, no special hardware",
                "Ready to try on a real SO-101 arm"],
         say="So, the takeaways. Show it a task fifty times, and it copies it nine times in ten. It trains in under an hour. And the next step is a real arm."),
]


def wrap_lines(draw, text, f, maxw):
    out = []
    for para in text.split("\n"):
        line = ""
        for w in para.split():
            t = (line + " " + w).strip()
            if draw.textlength(t, font=f) <= maxw: line = t
            else: out.append(line); line = w
        out.append(line)
    return out


def text_block(draw, x, y, text, f, fill, maxw, gap=1.25):
    for ln in wrap_lines(draw, text, f, maxw):
        draw.text((x, y), ln, font=f, fill=fill); y += int(f.size * gap)
    return y


def base_card(step, head, sub=None):
    im = Image.new("RGB", (W, H), GREEN); d = ImageDraw.Draw(im)
    y = 230
    if step:
        d.text((90, 190), step, font=font("m", 30), fill=CORAL); y = 245
    y = text_block(d, 90, y, head, font("b", 64), WHITE, W - 180, 1.12) + 20
    if sub: y = text_block(d, 90, y, sub, font("m", 34), LIME, W - 180, 1.35)
    return im, d, y


def render_static(sc):
    k = sc["kind"]
    if k == "title":
        im = Image.new("RGB", (W, H), GREEN); d = ImageDraw.Draw(im)
        y = text_block(d, 90, 230, sc["head"], font("b", 76), WHITE, W - 180, 1.1) + 24
        text_block(d, 90, y, sc["sub"], font("m", 36), LIME, W - 180)
        d.text((90, H - 80), "SO-101 robot arm  |  simulation  |  Hugging Face LeRobot", font=font("r", 22), fill=(170, 205, 190))
        return im
    if k == "card":
        return base_card(sc["step"], sc["head"], sc["sub"])[0]
    if k == "bars":
        im, d, y = base_card(sc["step"], sc["head"], sc["sub"])
        y += 30
        rows = [("10 demos", 0.43, "4 in 10"), ("25 demos", 0.77, "3 in 4"), ("50 demos", 0.90, "9 in 10")]
        for lab, v, txt in rows:
            d.text((90, y + 6), lab, font=font("m", 32), fill=WHITE)
            x0, x1 = 300, W - 260
            d.rectangle([x0, y, x1, y + 50], fill=(20, 95, 82))
            d.rectangle([x0, y, x0 + int((x1 - x0) * v), y + 50], fill=CORAL if v > 0.85 else LIME)
            d.text((x1 + 24, y + 6), txt, font=font("b", 32), fill=WHITE)
            y += 78
        return im
    if k == "takeaways":
        im, d, y = base_card(sc["step"], sc["head"])
        y += 20
        for i, it in enumerate(sc["items"]):
            d.ellipse([92, y + 8, 120, y + 36], fill=CORAL)
            d.text((99, y + 6), str(i + 1), font=font("b", 22), fill=WHITE)
            y = text_block(d, 145, y, it, font("m", 38), WHITE, W - 260) + 22
        return im


def clip_frames(sc, n):
    r = imageio.get_reader(SRC / sc["src"]); src_fps = r.get_meta_data()["fps"]
    frames = [f for f in r]; r.close()
    panel = Image.new("RGB", (W - 960, H), GREEN); d = ImageDraw.Draw(panel)
    d.text((34, 70), sc["step"], font=font("m", 26), fill=CORAL)
    y = text_block(d, 34, 112, sc["head"], font("b", 40), WHITE, W - 960 - 60, 1.12) + 18
    text_block(d, 34, y, sc["sub"], font("m", 25), LIME, W - 960 - 60, 1.4)
    d.text((34, H - 56), f"played at {sc['speed']:g}x speed", font=font("r", 18), fill=(170, 205, 190))
    out = []
    for i in range(n):
        t = sc["start"] + i / FPS * sc["speed"]
        f = frames[min(int(t * src_fps), len(frames) - 1)]
        im = Image.new("RGB", (W, H)); im.paste(Image.fromarray(f).resize((960, 720), Image.LANCZOS), (0, 0)); im.paste(panel, (960, 0))
        out.append(np.asarray(im))
    return out


def main():
    k = Kokoro(str(HERE / "kokoro" / "kokoro-v1.0.onnx"), str(HERE / "kokoro" / "voices-v1.0.bin"))
    audio, vid_parts = [], []
    sr = 24000
    for i, sc in enumerate(SCENES):
        s, sr = k.create(sc["say"], voice="af_heart", speed=1.0, lang="en-us")
        pad_pre, pad_post = 0.35, 0.65
        seg = np.concatenate([np.zeros(int(pad_pre * sr)), s, np.zeros(int(pad_post * sr))])
        seg = np.pad(seg, (0, max(0, int(sc.get("min_dur", 0) * sr) - len(seg))))
        n = int(round(len(seg) / sr * FPS)); seg = np.pad(seg, (0, max(0, int(n / FPS * sr) - len(seg))))[: int(n / FPS * sr)]
        audio.append(seg)
        frames = clip_frames(sc, n) if sc["kind"] == "clip" else [np.asarray(render_static(sc))] * n
        p = OUT / f"scene{i}.mp4"
        imageio.mimsave(p, frames, fps=FPS, quality=8, macro_block_size=8)
        vid_parts.append(p)
        print(i, sc["kind"], round(len(seg) / sr, 1), "s", flush=True)
    sf.write(OUT / "voice.wav", np.concatenate(audio).astype(np.float32), sr)
    (OUT / "list.txt").write_text("".join(f"file '{p}'\n" for p in vid_parts))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(OUT / "list.txt"), "-i", str(OUT / "voice.wav"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "medium", "-c:a", "aac", "-b:a", "128k",
                    "-shortest", "-movflags", "+faststart", sys.argv[1]], check=True)
    print("done", sys.argv[1])


if __name__ == "__main__":
    main()
