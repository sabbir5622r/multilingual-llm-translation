import re
import time

from src.common import atomic_json, choose_groups, paths, read_json, read_rows
from src.data import translated_key


def translate(config, system, device):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    spec = config["translators"][system]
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
                    if key in cache and cache[key]["status"] == "ok":
                        continue
                    inputs = tokenizer(text, return_tensors="pt", truncation=False).to(device)
                    if inputs.input_ids.shape[1] > spec["max_input_tokens"]:
                        raise ValueError(f"Translation input too long: {key}")
                    start = time.perf_counter()
                    try:
                        with torch.inference_mode():
                            output = model.generate(**inputs, forced_bos_token_id=target_token, do_sample=False, num_beams=1, max_new_tokens=spec["max_new_tokens"])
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
                            words = piece.split()
                            if depth > 6 or len(words) < 2:
                                raise ValueError(f"Chunk translation failed: {key}")
                            boundaries = [
                                match.end()
                                for match in re.finditer(r"[।.!?]+\s+", piece)
                                if piece[match.end():].strip()
                            ]
                            if boundaries:
                                cut = min(
                                    boundaries,
                                    key=lambda position: abs(position - len(piece) / 2),
                                )
                                left = piece[:cut].strip()
                                right = piece[cut:].strip()
                            else:
                                middle = len(words) // 2
                                left = " ".join(words[:middle])
                                right = " ".join(words[middle:])
                            return (
                                translate_piece(left, depth)
                                + " "
                                + translate_piece(right, depth)
                            )

                        if ids[-1] != tokenizer.eos_token_id:
                            result = split_and_translate(text, 0)
                        else:
                            result = tokenizer.decode(ids, skip_special_tokens=True).strip()
                        if not result:
                            raise ValueError("Empty translation")
                        cache[key] = {"status": "ok", "translation": result, "source": text, "language": language, "system": system,
                                      "revision": spec["revision"], "input_tokens": inputs.input_ids.shape[1], "output_tokens": len(ids),
                                      "split_chunks": split_chunks, "seconds": time.perf_counter() - start}
                    except Exception as error:
                        cache[key] = {"status": "error", "error": str(error)}
                        atomic_json(path, cache)
                        raise
                    atomic_json(path, cache)
