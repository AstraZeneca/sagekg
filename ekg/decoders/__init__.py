"""ekg.decoders — the container -> markdown decoders behind `ekg/decode/formats.py`.

Each format is a subpackage run as its own process, `python -m ekg.decoders.<format> to-md <file>`,
so the decode timeout can kill a hung file. It imports nothing from `ekg`. Each format's
libraries are dependencies of `sagekg`.
"""
