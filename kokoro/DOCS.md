# ComputerAV Kokoro voice

A natural-sounding voice for Home Assistant, running on the Hub itself (no cloud).
Kokoro-82M through kokoro-onnx, served with the Wyoming protocol on port 10210.

## Setup
1. Install and start this add-on (the first build downloads ~330 MB and takes a few minutes).
2. Settings > Devices & services > Add integration > Wyoming Protocol > host = the Hub's address, port 10210.
3. Settings > Voice assistants > your assistant > Text-to-speech = ComputerAV Kokoro, pick a voice.

## Options
- voice: computerav (default) = our own mix set by 'blend'. Or any single voice: a = US English, b = UK English; f = female, m = male.
- blend: the mix for 'computerav', e.g. am_michael:0.6,am_fenrir:0.4 (Gregg's pick, Dec 8 2026).
- speed: 0.5 - 2.0 (1.0 = normal).

## Notes
- Uses about 0.6 GB of memory. One sentence at a time (the Hub has 2 cores).
- Test numbers (Dec 8 2026, 2-core 2.1 GHz Xeon): a short sentence in ~1.3 s with the fp32 model (int8 was 2x slower).

## GPU voice (v0.3.0, 2026-12-09)

If you have a PC with a graphics card running Chatterbox TTS Server (port 8004), set `gpu_url`
(e.g. `http://192.168.1.50:8004`). Requests for the `computerav` voice then go to the PC first
(voice `gpu_voice`, default `Emily.wav`, with `gpu_exaggeration` / `gpu_temperature` / `gpu_cfg`).
If the PC is off, asleep or slow to answer (1 s knock), the add-on falls back to the Kokoro blend
and skips the PC for 60 seconds. Leave `gpu_url` empty to use Kokoro only.
The PC must allow incoming TCP 8004 from the local network (Windows Firewall).
