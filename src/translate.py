import time

from src.common import atomic_json, choose_groups, paths, read_json, read_rows
from src.data import translated_key


def translate(config, system, device):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    spec = config["translators"][system]
    if spec["kind"] == "m2m":
        return translate_m2m(config, device)
    base, _ = paths(config)
    path = base / "translations.json"
    cache = read_json(path) if path.exists() else {}
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"])
    model = AutoModelForSeq2SeqLM.from_pretrained(spec["id"], revision=spec["revision"]).to(device).eval()
    for dataset in config["datasets"]:
        for language, info in config["languages"].items():
            source = base / dataset / f"{language}.jsonl"
            if not source.exists():
                continue
            if spec["kind"] == "m2m" and language not in spec["languages"]:
                raise ValueError(f"Unsupported translation language {language}")
            tokenizer.src_lang = info["nllb"] if spec["kind"] == "nllb" else language
            target_token = tokenizer.convert_tokens_to_ids("eng_Latn") if spec["kind"] == "nllb" else tokenizer.get_lang_id("en")
            for row in choose_groups(read_rows(source), config["translation_groups"], config["seed"] + 1):
                for text in [row["a"], row["b"], *row["options"]]:
                    key = translated_key(system, spec, language, text)
                    if key in cache and cache[key]["status"] == "ok" and "num_beams" in cache[key]:
                        continue
                    inputs = tokenizer(text, return_tensors="pt", truncation=False).to(device)
                    if inputs.input_ids.shape[1] > spec["max_input_tokens"]:
                        raise ValueError(f"Translation input too long: {key}")
                    start = time.perf_counter()
                    try:
                        with torch.inference_mode():
                            output = model.generate(**inputs, forced_bos_token_id=target_token, do_sample=False, num_beams=1, max_new_tokens=spec["max_new_tokens"])
                        ids = output[0].tolist()
                        beams = 1
                        if ids[-1] != tokenizer.eos_token_id:
                            beams = 4
                            with torch.inference_mode():
                                output = model.generate(
                                    **inputs,
                                    forced_bos_token_id=target_token,
                                    forced_eos_token_id=None,
                                    do_sample=False,
                                    num_beams=beams,
                                    max_new_tokens=spec["max_new_tokens"],
                                )
                            ids = output[0].tolist()
                        split_chunks = 0

                        def translate_piece(piece, depth=0):
                            nonlocal split_chunks
                            piece_inputs = tokenizer(
                                piece, return_tensors="pt", truncation=False
                            ).to(device)
                            with torch.inference_mode():
                                piece_ids = model.generate(
                                    **piece_inputs,
                                    forced_bos_token_id=target_token,
                                    forced_eos_token_id=None,
                                    do_sample=False,
                                    num_beams=4,
                                    max_new_tokens=spec["max_new_tokens"],
                                )[0].tolist()
                            if piece_ids[-1] == tokenizer.eos_token_id:
                                decoded = tokenizer.decode(
                                    piece_ids, skip_special_tokens=True
                                ).strip()
                                if decoded:
                                    split_chunks += 1
                                    return decoded
                            return split_and_translate(piece, depth + 1)

                        def split_and_translate(piece, depth):
                            import re

                            words = piece.split()
                            if depth > 6 or len(words) < 2:
                                raise ValueError(f"Chunk translation failed: {key}")

                            boundaries = [
                                match.end()
                                for match in re.finditer(r"[।.!?]+\s+", piece)
                                if piece[match.end():].strip()
                            ]
                            if boundaries:
                                cut = min(boundaries, key=lambda pos: abs(pos - len(piece) / 2))
                                left, right = piece[:cut].strip(), piece[cut:].strip()
                            else:
                                middle = len(words) // 2
                                left = " ".join(words[:middle])
                                right = " ".join(words[middle:])
                            return translate_piece(left, depth) + " " + translate_piece(right, depth)

                        if ids[-1] != tokenizer.eos_token_id:
                            result = split_and_translate(text, 0)
                        else:
                            result = tokenizer.decode(ids, skip_special_tokens=True).strip()
                        if not result:
                            raise ValueError("Empty translation")
                        cache[key] = {"status": "ok", "translation": result, "source": text, "language": language, "system": system,
                                      "revision": spec["revision"], "input_tokens": inputs.input_ids.shape[1], "output_tokens": len(ids), "num_beams": beams, "split_chunks": split_chunks, "seconds": time.perf_counter() - start}
                    except Exception as error:
                        cache[key] = {"status": "error", "error": str(error)}
                        atomic_json(path, cache)
                        raise
                    atomic_json(path, cache)


def translate_m2m(config, device):
    import re
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    data_dir, _ = paths(config)
    cache_path = data_dir / "translations.json"
    cache = read_json(cache_path) if cache_path.exists() else {}
    spec = config["translators"]["m2m"]
    rows = read_rows(data_dir / "belebele/bn.jsonl")
    texts = list(dict.fromkeys(
        text for row in rows for text in (row["a"], row["b"], *row["options"])
    ))

    tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"])
    tokenizer.src_lang = "bn"
    model = AutoModelForSeq2SeqLM.from_pretrained(
        spec["id"], revision=spec["revision"]
    ).to(device).eval()

    target = tokenizer.get_lang_id("en")
    eos = tokenizer.eos_token_id
    protocol = config["translation_protocol"]
    limits = config["segment_budget"]
    positions = model.config.max_position_embeddings

    def translate_piece(text, depth=0):
        inputs = tokenizer(text, return_tensors="pt", truncation=False)
        input_tokens = inputs.input_ids.shape[1]

        if input_tokens <= min(spec["max_input_tokens"], positions):
            budget = min(spec["max_new_tokens"], positions - 1, limits["maximum"], max(limits["minimum"], limits["multiplier"] * input_tokens))
            with torch.inference_mode():
                ids = model.generate(
                    **inputs.to(device),
                    forced_bos_token_id=target,
                    forced_eos_token_id=None,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=budget,
                )[0].tolist()

            translation = tokenizer.decode(ids, skip_special_tokens=True).strip()
            if ids[-1] == eos and translation:
                return translation, 1, len(ids) - 1

        boundaries = [
            match.end() for match in re.finditer(r"[।.!?]+\s+", text)
            if text[:match.end()].strip() and text[match.end():].strip()
        ]
        if not boundaries:
            boundaries = [
                match.end() for match in re.finditer(r"\s+", text)
                if text[:match.end()].strip() and text[match.end():].strip()
            ]
        if depth >= limits["depth"] or not boundaries:
            raise ValueError(f"No complete translation for text beginning {text[:100]!r}")

        split = min(boundaries, key=lambda index: abs(index - len(text) / 2))
        left, left_chunks, left_tokens = translate_piece(text[:split].strip(), depth + 1)
        right, right_chunks, right_tokens = translate_piece(text[split:].strip(), depth + 1)
        return left + " " + right, left_chunks + right_chunks, left_tokens + right_tokens

    keys = [translated_key("m2m", spec, "bn", text) for text in texts]
    cached = sum(
        cache.get(key, {}).get("status") == "ok"
        and cache[key].get("protocol") == protocol
        for key in keys
    )
    print(f"Starting with {cached}/{len(texts)} cached translations.", flush=True)

    for index, (key, text) in enumerate(zip(keys, texts), start=1):
        previous = cache.get(key, {})
        if previous.get("status") != "ok" or previous.get("protocol") != protocol:
            start = time.perf_counter()
            try:
                translation, chunks, output_tokens = translate_piece(text)
            except Exception as error:
                cache[key] = {
                    "status": "error", "source": text,
                    "protocol": protocol, "error": str(error),
                }
                atomic_json(cache_path, cache)
                raise RuntimeError(f"M2M100 failed at item {index}/{len(texts)}: {key}") from error

            cache[key] = {
                "status": "ok", "translation": translation, "source": text,
                "language": "bn", "system": "m2m", "revision": spec["revision"],
                "protocol": protocol, "chunks": chunks, "output_tokens": output_tokens,
                "seconds": time.perf_counter() - start,
            }
            atomic_json(cache_path, cache)

        if index == 1 or index % 10 == 0 or index == len(texts):
            print(f"M2M100: {index}/{len(texts)} translations saved", flush=True)
