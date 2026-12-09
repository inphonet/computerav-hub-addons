#!/usr/bin/env python3
"""ComputerAV Kokoro voice - a Wyoming text-to-speech server for Home Assistant (v0.2.0, 2026-12-08).

Kokoro-82M (ONNX fp32 - 2x faster than int8 on x86 CPUs in our test, ~575 MB RAM) via kokoro-onnx. Home Assistant adds it with the Wyoming integration
(host = the Hub, port 10210). Options come from /data/options.json (add-on) or the command line.
"""
import argparse, asyncio, json, logging, os, re, time
from functools import partial

import numpy as np
from kokoro_onnx import Kokoro
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncEventHandler, AsyncServer
from wyoming.tts import Synthesize

VERSION = "0.2.0"
_LOG = logging.getLogger("computerav-kokoro")
ATTR = Attribution(name="hexgrad / thewh1teagle", url="https://github.com/thewh1teagle/kokoro-onnx")
# Kokoro voice names start with a language letter: a = US English, b = UK English.
LANG_OF = {"a": "en-us", "b": "en-gb"}


def voice_language(name: str) -> str:
    return LANG_OF.get(name[:1], "en-us")


BLEND_NAME = "computerav"  # our own mixed voice (Gregg's pick Dec 8 2026: 60% am_michael + 40% am_fenrir)


def parse_blend(kokoro: Kokoro, spec: str):
    """'am_michael:0.6,am_fenrir:0.4' -> one voice style (weighted average). None if empty / bad."""
    parts = []
    for item in (spec or "").split(","):
        if ":" not in item:
            continue
        name, w = item.split(":", 1)
        name = name.strip()
        if name in kokoro.get_voices():
            parts.append((name, float(w)))
    if not parts:
        return None, None
    total = sum(w for _, w in parts) or 1.0
    style = sum(kokoro.get_voice_style(n) * (w / total) for n, w in parts)
    return style, voice_language(parts[0][0])


def build_info(kokoro: Kokoro, has_blend: bool = False) -> Info:
    voices = ([BLEND_NAME] if has_blend else []) + [v for v in sorted(kokoro.get_voices()) if v[:1] in LANG_OF]
    return Info(tts=[TtsProgram(
        name="computerav-kokoro", attribution=ATTR, installed=True,
        description="ComputerAV Kokoro voice (Kokoro-82M, runs on the Hub)", version=VERSION,
        voices=[TtsVoice(name=v, attribution=ATTR, installed=True, description=v, version=None,
                         languages=[voice_language(v).replace("en-us", "en_US").replace("en-gb", "en_GB"), "en"])
                for v in voices])])


class Handler(AsyncEventHandler):
    def __init__(self, info: Info, kokoro: Kokoro, args, lock: asyncio.Lock, *a, **kw):
        super().__init__(*a, **kw)
        self.info, self.kokoro, self.args, self.lock = info, kokoro, args, lock

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.info.event())
            return True
        if not Synthesize.is_type(event.type):
            return True
        syn = Synthesize.from_event(event)
        text = re.sub(r"\s+", " ", syn.text or "").strip()
        voice = (syn.voice.name if syn.voice and syn.voice.name else None) or self.args.voice
        if voice != BLEND_NAME and voice not in self.kokoro.get_voices():
            voice = self.args.voice
        if voice == BLEND_NAME and self.args.blend_style is None:
            voice = "af_heart"
        style = self.args.blend_style if voice == BLEND_NAME else voice
        lang = self.args.blend_lang if voice == BLEND_NAME else voice_language(voice)
        t0 = time.monotonic()
        async with self.lock:  # one at a time - the Hub has 2 cores
            samples, rate = await asyncio.get_running_loop().run_in_executor(
                None, partial(self.kokoro.create, text or " ", voice=style, speed=self.args.speed, lang=lang))
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        _LOG.info("%.2fs audio in %.2fs, voice %s: %s", len(samples) / rate, time.monotonic() - t0, voice, text[:80])
        await self.write_event(AudioStart(rate=rate, width=2, channels=1).event())
        step = rate * 2  # ~1 s per chunk
        for i in range(0, len(pcm), step):
            await self.write_event(AudioChunk(audio=pcm[i:i + step], rate=rate, width=2, channels=1).event())
        await self.write_event(AudioStop().event())
        return True


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--uri", default="tcp://0.0.0.0:10210")
    p.add_argument("--model", default="/models/kokoro-v1.0.onnx")
    p.add_argument("--voices", default="/models/voices-v1.0.bin")
    p.add_argument("--voice", default=BLEND_NAME)
    p.add_argument("--blend", default="am_michael:0.6,am_fenrir:0.4")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--options", default="/data/options.json")
    args = p.parse_args()
    if os.path.exists(args.options):  # Home Assistant add-on options
        with open(args.options) as f:
            o = json.load(f)
        args.voice = o.get("voice", args.voice)
        args.blend = o.get("blend", args.blend)
        args.speed = float(o.get("speed", args.speed))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    kokoro = Kokoro(args.model, args.voices)
    args.blend_style, args.blend_lang = parse_blend(kokoro, args.blend)
    _LOG.info("ComputerAV Kokoro voice %s ready on %s (voice %s, speed %s)", VERSION, args.uri, args.voice, args.speed)
    info, lock = build_info(kokoro, args.blend_style is not None), asyncio.Lock()
    await AsyncServer.from_uri(args.uri).run(partial(Handler, info, kokoro, args, lock))


if __name__ == "__main__":
    asyncio.run(main())
