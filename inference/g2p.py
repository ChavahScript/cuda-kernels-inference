"""Generate the phoneme strings of inference/texts.json once, with misaki[en] (SPEC 9).

    uv run --group inference --with "misaki[en]" python -m inference.g2p

Each text is split into sentences (inference/metrics.py) and each sentence is converted to
American-English phonemes. The result is written back into texts.json together with the misaki
version, and committed, so every later run uses the same tokens without G2P.
"""

from __future__ import annotations

import json
import sys
from importlib.metadata import version

from inference.metrics import split_sentences
from inference.model import TEXTS_FILE


def main() -> int:
    from misaki import en

    try:
        from misaki import espeak

        fallback = espeak.EspeakFallback(british=False)
    except Exception as err:  # espeak is only for words missing from the dictionary
        print(f"no espeak fallback: {err}", file=sys.stderr)
        fallback = None
    g2p = en.G2P(trf=False, british=False, fallback=fallback)

    data = json.loads(TEXTS_FILE.read_text())
    for entry in data["texts"]:
        sentences = []
        for sentence in split_sentences(entry["text"]):
            phonemes, _ = g2p(sentence)
            if not phonemes or "❓" in phonemes:
                raise SystemExit(f"G2P failed on: {sentence!r} -> {phonemes!r}")
            sentences.append({"text": sentence, "phonemes": phonemes})
        entry["sentences"] = sentences
    data["g2p"] = {"package": "misaki", "version": version("misaki"), "voice_accent": "en-US"}
    TEXTS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {TEXTS_FILE} with misaki {data['g2p']['version']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
