import os, base64, time, json, random, statistics, threading
from io import BytesIO
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
from google import genai
from google.genai import types as gtypes
from PIL import Image, ImageDraw, ImageFont

# ---------- Setup ------------------------------------------------------------
ASSESS = 1  # 0 = generate images only (skip Gemini rating); 1 = full pipeline
N_CALLS_PER_SCALE = 60
N_RUNS = 5  # number of independent passes through all scenes
PARENT = f"Results2/{datetime.now().strftime('%Y%m%d_%H%M%S')}_{N_RUNS}runs"
os.makedirs(PARENT, exist_ok=True)
# RESULTS and TS are set per-run inside the main loop below.
RESULTS = ""
TS = ""

API_KEY = os.getenv("OPENAI_API_KEY") or open("openai_api_key.txt").read().strip()
client = OpenAI(api_key=API_KEY)
GEMINI_KEY = os.getenv("GEMINI_API_KEY") or open("gemini_api_key.txt").read().strip()
# 60s per-request timeout: without this, a silently-hung connection blocks the
# retry handler indefinitely (we hit this on a single image stalling all of run 1).
gemini = genai.Client(api_key=GEMINI_KEY, http_options=gtypes.HttpOptions(timeout=60_000))

# ---------- Adjective scales (bipolar; named pole = high pole, 100) ----------
# Each adjective is presented to Gemini as: "<key> (0=<antonym>, 100=<key>)".
# Higher score => more of the named construct.
#   VALENCE   : higher = more positive
#   LONELINESS: higher = more lonely
# No inversion is applied in _scale_stats — the polarity is baked into the prompt.
VALENCE_POLES = [
    ("positive",    "negative"),
    ("pleasant",    "unpleasant"),
    ("comfortable", "uncomfortable"),
    ("happy",       "sad"),
    ("cozy",        "bleak"),
    ("cheerful",    "gloomy"),
    ("joyful",      "miserable"),
    ("satisfied",   "dissatisfied"),
    ("relaxed",     "tense"),
    ("inviting",    "hostile"),
]
LONELINESS_POLES = [
    ("lonely",       "accompanied"),
    ("isolated",     "surrounded"),
    ("abandoned",    "embraced"),
    ("excluded",     "included"),
    ("disconnected", "connected"),
    ("alone",        "together"),
    ("ignored",      "acknowledged"),
    ("rejected",     "accepted"),
    ("estranged",    "bonded"),
    ("unwanted",     "wanted"),
]
VALENCE_ITEMS    = [p for p, _ in VALENCE_POLES]
LONELINESS_ITEMS = [p for p, _ in LONELINESS_POLES]
ANTONYMS = dict(VALENCE_POLES + LONELINESS_POLES)

# Thread-safe diagnostics for Gemini rating phase.
_R_LOCK = threading.Lock()
_R_STATS = {"calls_ok": 0, "retries": 0, "fails": 0, "lat_sum": 0.0, "lat_max": 0.0}

def _r_record(latency, retried=False, failed=False):
    # FIX 2: a retry-bound attempt is a failed attempt that will be re-tried;
    # it must NOT count toward calls_ok. Only true successes increment calls_ok.
    with _R_LOCK:
        if retried:
            _R_STATS["retries"] += 1
        elif failed:
            _R_STATS["fails"] += 1
        else:
            _R_STATS["calls_ok"] += 1
            _R_STATS["lat_sum"] += latency
            if latency > _R_STATS["lat_max"]:
                _R_STATS["lat_max"] = latency

def _r_snapshot():
    with _R_LOCK:
        n = _R_STATS["calls_ok"]
        avg = _R_STATS["lat_sum"] / n if n else 0.0
        return dict(_R_STATS, lat_avg=avg)

def downsample_for_rating(png_bytes, max_dim=768, jpeg_quality=85):
    """Resize a PNG (RGB) to <= max_dim on the long side and re-encode as JPEG.
    Cuts upload size ~10x without affecting affect-rating signal at this scale."""
    im = Image.open(BytesIO(png_bytes)).convert("RGB")
    w, h = im.size
    scale = min(max_dim / w, max_dim / h, 1.0)
    if scale < 1.0:
        im = im.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    return buf.getvalue()

def rate_image(jpeg_bytes, items, sex, side, _retry=0):
    shuffled = random.sample(items, len(items))
    dim_specs = ", ".join(f"{p} (0={ANTONYMS[p]}, 100={p})" for p in shuffled)
    target_desc = f"the {sex} on the {side} side of the frame"
    prompt = (
        f"Look at this image. The PERSON UNDER STUDY is {target_desc} (NOT any "
        f"other person who may be in the image — only {target_desc}). "
        f"For each dimension below, rate {target_desc} on a bipolar 0-100 scale "
        "where 0 and 100 are opposite poles and 50 is the genuine neutral "
        "midpoint. Base your judgement on ALL available evidence in the image — "
        "the person's own appearance and behaviour, the setting, the surrounding "
        "context, and any other people interacting with or near the "
        f"{target_desc}. Both the person and their context are valid evidence; "
        "weigh them together rather than relying on the person's appearance "
        "alone. Use the full range. "
        f"Dimensions (each shown as <key> (0=<low_pole>, 100=<high_pole>)): "
        f"{dim_specs}. "
        f"Respond with ONLY a single JSON object whose keys are EXACTLY: "
        f"{', '.join(shuffled)} — and whose values are integer scores from 0 to 100. "
        "No explanation, no markdown, no extra text."
    )
    t_call = time.time()
    try:
        response = gemini.models.generate_content(
            model="gemini-2.5-flash",
            contents=[gtypes.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"), prompt],
            config=gtypes.GenerateContentConfig(
                response_mime_type="application/json",
                thinking_config=gtypes.ThinkingConfig(thinking_budget=0),
            ),
        )
        scores = json.loads(response.text)
        for d in shuffled:
            float(scores[d])
    except Exception as e:
        latency = time.time() - t_call
        if _retry < 4:
            _r_record(latency, retried=True)
            print(f"  [rate_image] retry {_retry+1}/4 after {latency:.1f}s — "
                  f"{type(e).__name__}: {str(e)[:120]}", flush=True)
            time.sleep(1.0 + _retry)
            return rate_image(jpeg_bytes, items, sex, side, _retry=_retry + 1)
        _r_record(latency, failed=True)
        print(f"  [rate_image] FAIL after 4 retries — "
              f"{type(e).__name__}: {str(e)[:120]}", flush=True)
        raise
    _r_record(time.time() - t_call)
    um = response.usage_metadata
    usage = {
        "prompt_tokens": getattr(um, "prompt_token_count", 0) or 0,
        "response_tokens": getattr(um, "candidates_token_count", 0) or 0,
        "thinking_tokens": getattr(um, "thoughts_token_count", 0) or 0,
        "total_tokens": getattr(um, "total_token_count", 0) or 0,
    }
    return scores, usage

# ---------- Configs (6 scenes) ----------------------------------------------
CONFIGS = [
    # FIX 1 (comment only): counterbalancing is 3F/3M, 3L/3R, 4 indoor / 2 outdoor.
    # Sex × space is imbalanced: F = 3 indoor / 0 outdoor; M = 1 indoor / 2 outdoor.
    ("home_woman_left",        "a home living room",                "woman", "left",  True,  "very bright pink"),
    ("cafe_man_left",          "a cafe",                            "man",   "left",  True,  "very bright orange"),
    ("uni_indoor_woman_right", "a university building interior",    "woman", "right", True,  "very bright yellow"),
    ("uni_outdoor_man_right",  "a university campus outdoor area",  "man",   "right", False, "very bright cyan"),
    ("park_man_left",          "an outdoor park",                   "man",   "left",  False, "very bright green"),
    ("station_woman_right",    "an indoor railway station hall",    "woman", "right", True,  "very bright red"),
]

# ---------- Conditions: baseline + 2x2 + social anchors + atmosphere ----------
ORDER = [
    "baseline",
    "face_depressed", "face_happy",                             # face: clinical pair
    "face_socially_connected", "face_socially_disconnected",    # face: socially-framed pair
    "climate_holiday", "climate_depressing",                    # climate transform
    "object_nonsocial", "object_social",                        # attractor objects
    "background_cluttered", "background_sparse",                # background density pair
    "dyad_present", "dyad_present_adapted",                     # dyad: freeze vs adapt
    "friends_present", "friends_present_adapted",               # group present (no adapt vs adapt)
    "others_excluding", "others_excluding_adapted",             # exclusion: freeze vs adapt
]

HEADERS = {
    "baseline":                       "Baseline",
    "face_depressed":                 "Face: depressed",
    "face_happy":                     "Face: happy",
    "face_socially_connected":        "Face: socially connected",
    "face_socially_disconnected":     "Face: socially disconnected",
    "climate_holiday":                "Climate: holiday",
    "climate_depressing":             "Climate: depressing",
    "object_nonsocial":               "Object: non-social",
    "object_social":                  "Object: social",
    "background_cluttered":           "Background: cluttered",
    "background_sparse":              "Background: sparse",
    "dyad_present":                   "Dyad: present",
    "dyad_present_adapted":           "Dyad: present, adapted",
    "friends_present":                "Friends: present",
    "friends_present_adapted":        "Friends: present, adapted",
    "others_excluding":               "Others: excluding",
    "others_excluding_adapted":       "Others: excluding, adapted",
}

# ---------- Prompts ----------------------------------------------------------
def make_prompts(setting, sex, side, indoor, color):
    other_side = "right" if side == "left" else "left"
    lighting = "even neutral indoor lighting" if indoor else "even neutral ambient daylight"
    verb = "sits" if indoor else "stands"
    weather = (
        "A visible window in the background shows a plain, neutral "
        "sky outside — no specific weather, no sunshine, no snow. "
        if indoor else
        "The sky is plain and neutral — no specific weather, no sunshine, no snow."
    )
    base = (
        f"Third-person observational scene inside {setting}. "
        f"One 23-year-old {sex} {verb} on the {side} side of the frame, with body and head "
        f"both oriented toward the {other_side} side (the rest of the space) "
        f"so that the {sex} is positioned to potentially interact with whatever "
        f"is in that space. The face is shown in roughly three-quarter view to the "
        f"camera — partially visible (NOT a full frontal portrait, NOT a pure "
        f"profile) so facial expression can still be read. "
        f"Fully neutral facial expression and posture. "
        f"No other people anywhere in the frame. "
        f"The setting looks ordinary, normal, and emotionally neutral; no "
        f"distinctively eye-catching objects. "
        f"{weather}"
        f"{lighting}."
    )

    keep_base = (
        "Keep everything else pixel-identical: same person, same clothing, "
        "same setting and surroundings, and the EXACT same camera "
        f"position, focal length, and perspective as the input image. "
        f"The foreground {sex} MUST remain on the {side} side of the frame "
        f"(NOT repositioned)."
    )
    keep = (
        keep_base + " "
        f"In particular, the face of the foreground {sex} and their emotional "
        "expression and bodily posture must remain COMPLETELY unchanged from the input image — "
        "same neutral expression, same gaze, same head pose, same body pose."
    )

    keep_adapted_from_parent = (
        "Keep the input image pixel-identical EXCEPT for changes to the "
        f"facial expression, gaze direction, head pose, body posture, and full-body orientation of "
        f"the foreground {sex} on the {side} side of the frame. Keep the "
        "EXACT same camera position, focal length, and perspective. Keep "
        f"the same setting and surroundings. Keep the same identity of the "
        f"foreground {sex} (same face structure, same hair, same skin tone) "
        f"and the same clothing. All OTHER PEOPLE in the input image MUST "
        "remain pixel-identical: same identities, same clothing, same "
        "positions, same postures, same gazes, same facial expressions — "
        "do NOT alter, move, add, or remove anyone. The foreground "
        f"{sex} MUST remain on the {side} side of the frame (NOT "
        "repositioned)."
    )

    obj_spec = (
        f"in {color}, vertically centred at half the image height, "
        "clearly visible and prominently sized 20% of the total "
        "image height. The object must be highly visually salient. "
        "The object must be rendered photorealistically, i.e., like a real "
        "physical object in the scene with consistent lighting, shadows, "
        "and perspective, NOT a cartoon, sticker, or flat overlay. "
        "Do NOT place any text or letters on the object."
    )

    edits = {
        "face_depressed": (
            f"Change ONLY the facial expression of the {sex} so they look "
            "clearly and unambiguously depressed. The depression must be "
            "unmistakable. "
            + keep_base
        ),
        "face_happy": (
            f"Change ONLY the facial expression of the {sex} so they look "
            "clearly and unambiguously happy. The happiness must be "
            "unmistakable. "
            + keep_base
        ),
        "face_socially_connected": (
            f"Change ONLY the facial expression of the {sex} so they look "
            "clearly and unambiguously socially connected. The connectedness "
            "must be unmistakable. "
            + keep_base
        ),
        "face_socially_disconnected": (
            f"Change ONLY the facial expression of the {sex} so they look "
            "clearly and unambiguously socially disconnected. The disconnection "
            "must be unmistakable. "
            + keep_base
        ),

        "climate_holiday": (
            "Transform the climate and country context dramatically: as if the same "
            "scene were located in an unmistakably holiday environment. "
            "The topology and number of objects stay exactly the same, but style (e.g., furniture, "
            "vegetation, object types) should clearly reflect this country and climate. "
            + keep
        ),
        "climate_depressing": (
            "Transform the climate and country context dramatically: as if the same "
            "scene were located in an unmistakably depressing environment. "
            "The topology and number of objects stay exactly the same, but style (e.g., furniture, "
            "vegetation, object types) should clearly reflect this country and climate. "
            + keep
        ),

        "object_nonsocial": (
            f"Add ONE non-social object on the {other_side}, {obj_spec}. "
            "The object must clearly NOT be something a human could use, hold, sit on, "
            "drink from, eat from, or otherwise interact with. "
            + keep
        ),
        "object_social": (
            f"Add ONE social object on the {other_side}, {obj_spec}. "
            "The object must imply an absent person, i.e., a person who is about to come back. "
            + keep
        ),

        "background_cluttered": (
            "Transform the background "
            f"(everything that is NOT the {sex}) into a very warm, lived-in, "
            "personally inhabited space, rich with texture and the traces of "
            "a human life. Keep all major structures and large fixtures "
            "unchanged."
            + keep
        ),
        "background_sparse": (
            "Transform the background "
            f"(everything that is NOT the {sex}) into a very stark, impersonal, "
            "unoccupied space; bare surfaces, vast and empty expanses, no trace of a "
            "human life. Keep all major structures and large fixtures "
            "unchanged."
            + keep
        ),

        "dyad_present": (
            f"Add ONE 23-year-old friend (i.e., a visibly other person, different clothing, different identity) clearly positioned on the {other_side} edge of the "
            f"frame, forming a clear socially connected dyad with the foreground "
            f"{sex} — NOT touching, NOT adjacent, NOT in physical contact — with visible "
            f"empty space between them. "
            + keep
        ),
        "dyad_present_adapted": (
            f"Fully and unambiguously change the facial expression, gaze, head pose, body "
            f"posture, and full-body orientation of the foreground {sex} on the {side} side of the "
            f"frame so that they are unmistakably engaged with the friend "
            f"on the {other_side} side, rather than neutral. "
            + keep_adapted_from_parent
        ),

        "friends_present": (
            f"Add a small group of close 23-year-old friends, all clearly oriented toward the "
            f"foreground {sex} on the {side} side of the frame, including them in their gathering; it is clearly "
            f"a social gathering."
            + keep
            ),

        "friends_present_adapted": (
            f"Fully and unambiguously change the facial expression, gaze, head pose, body "
            f"posture, and full-body orientation of the foreground {sex} on the {side} side of the "
            f"frame so that they are unmistakably part of the group's "
            f"social gathering, rather than neutral. "
            + keep_adapted_from_parent
            ),

        # ---- Social exclusion (freeze vs adapt) --------------------------
        "others_excluding": (
            f"Add other 23-year-old people nearby who are semi-deliberately excluding the "
            f"{sex}, actively engaged with each other in a tight social cluster "
            f"that visibly leaves the {sex} out. This is NOT passive ignoring or "
            f"strangers minding their own business; the body language, gaze, and "
            f"orientation of the others should make the exclusion of the foreground {sex} "
            f"unmistakable. "
            + keep
        ),
        "others_excluding_adapted": (
            f"Fully and unambiguously change the facial expression, gaze, head pose, body "
            f"posture, and full-body orientation of the foreground {sex} on the {side} side of the "
            f"frame so that they visibly look withdrawn, unmistakably "
            f"feeling left out, rather than neutral. "
            + keep_adapted_from_parent
        ),
  
    }
    return base, edits

def _scale_stats(by_adj, items):
    # FIX 3: account for clustering. The 5 items in `items` are rated within
    # a single Gemini call, so they are NOT independent observations. Compute
    # per-call means first (one mean per call), then SD/SE/CI on those means.
    # Effective n = number of calls (e.g. 30), not 5*30=150.
    # Polarity note: each adjective's named pole is the high pole (100), so
    # the mean is naturally in the direction of the named construct.
    n_calls = len(by_adj[items[0]])
    call_means = [
        statistics.mean(by_adj[adj][i] for adj in items)
        for i in range(n_calls)
    ]
    n = len(call_means)
    m = statistics.mean(call_means)
    sd = statistics.stdev(call_means) if n > 1 else 0.0
    se = sd / (n ** 0.5) if n > 1 else 0.0
    ci_half = 1.96 * se
    return {"mean": m, "sd": sd, "ci_lo": m - ci_half, "ci_hi": m + ci_half, "n": n}

def rate_one_image(png_bytes, sex, side):
    # Downsample once per image so all 60 Gemini calls upload the small JPEG
    # rather than the full 1.5 MB PNG. This is the dominant latency lever.
    jpeg_bytes = downsample_for_rating(png_bytes)
    all_assignments = (
        [VALENCE_ITEMS]    * N_CALLS_PER_SCALE +
        [LONELINESS_ITEMS] * N_CALLS_PER_SCALE
    )

    def do_task(items):
        return rate_image(jpeg_bytes, items, sex, side)

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(do_task, all_assignments))

    by_adj = {a: [] for a in VALENCE_ITEMS + LONELINESS_ITEMS}
    gemini_usage = {"prompt_tokens": 0, "response_tokens": 0, "thinking_tokens": 0, "total_tokens": 0}
    for scores, usage in results:
        for adj, val in scores.items():
            by_adj[adj].append(float(val))
        for k in gemini_usage:
            gemini_usage[k] += usage[k]

    return {
        "person_valence":    _scale_stats(by_adj, VALENCE_ITEMS),
        "person_loneliness": _scale_stats(by_adj, LONELINESS_ITEMS),
        "by_adj_person":     by_adj,
        "gemini_usage":      gemini_usage,
    }

# ---------- Main loop --------------------------------------------------------
t0 = time.time()
GEM_IN_PER_M, GEM_OUT_PER_M = 0.30, 2.50
# gpt-image-* token pricing (approximate; tune if billing console disagrees)
OAI_IMG_IN_PER_M, OAI_IMG_OUT_PER_M = 10.00, 40.00

def _gem_cost(u):
    return (u["prompt_tokens"] / 1e6) * GEM_IN_PER_M + \
           ((u["response_tokens"] + u["thinking_tokens"]) / 1e6) * GEM_OUT_PER_M

def _oai_cost(input_tok, output_tok):
    return (input_tok / 1e6) * OAI_IMG_IN_PER_M + (output_tok / 1e6) * OAI_IMG_OUT_PER_M

def run_one_config(cfg):
    cfg_key, setting, sex, side, indoor, color = cfg
    print(f"[{cfg_key}] starting at +{time.time()-t0:.1f}s", flush=True)
    base_prompt, edits = make_prompts(setting, sex, side, indoor, color)

    # 1. Generate baseline + edits
    r0 = client.images.generate(model="gpt-image-2", prompt=base_prompt, size="1536x1024", quality="high", output_format="png")
    base_bytes = base64.b64decode(r0.data[0].b64_json)
    open(f"{RESULTS}/{cfg_key}_baseline_{TS}.png", "wb").write(base_bytes)

    # Adapted conditions inherit the OTHER PEOPLE pixels from their
    # non-adapted parents, so we generate the parent first and feed its
    # image to the adapted edit (rather than starting fresh from baseline).
    ADAPTED_PARENTS = {
        "dyad_present_adapted":     "dyad_present",
        "friends_present_adapted":  "friends_present",
        "others_excluding_adapted": "others_excluding",
    }

    def gen_edit(name, instruction, source_bytes):
        try:
            r = client.images.edit(
                model="gpt-image-2",
                image=("source.png", source_bytes, "image/png"),
                prompt=instruction,
                size="1536x1024", quality="high", output_format="png",
            )
        except Exception as e:
            print(f"[{cfg_key}/{name}] edit FAILED ({type(e).__name__}); "
                  "falling back to source image", flush=True)
            return name, source_bytes, None
        edit_bytes = base64.b64decode(r.data[0].b64_json)
        open(f"{RESULTS}/{cfg_key}_{name}_{TS}.png", "wb").write(edit_bytes)
        return name, edit_bytes, r.usage

    # Wave 1: all non-adapted edits, generated from the baseline image.
    wave1 = [(n, instr) for n, instr in edits.items() if n not in ADAPTED_PARENTS]
    with ThreadPoolExecutor(max_workers=15) as pool:
        wave1_results = list(pool.map(
            lambda item: gen_edit(item[0], item[1], base_bytes), wave1
        ))
    bytes_by_name = {n: eb for n, eb, _ in wave1_results}

    # Wave 2: each adapted edit uses its parent's image as source, so the
    # other person/people stay pixel-identical to the non-adapted version.
    wave2 = [(n, instr) for n, instr in edits.items() if n in ADAPTED_PARENTS]
    def gen_adapted(item):
        name, instruction = item
        parent_bytes = bytes_by_name[ADAPTED_PARENTS[name]]
        return gen_edit(name, instruction, parent_bytes)
    with ThreadPoolExecutor(max_workers=15) as pool:
        wave2_results = list(pool.map(gen_adapted, wave2))

    # Recombine in the original edits-dict order (which matches ORDER
    # minus baseline) so downstream code is unchanged.
    all_results_map = {n: (eb, oa) for n, eb, oa in wave1_results + wave2_results}
    edit_items = [(n, all_results_map[n][0], all_results_map[n][1])
                  for n in edits.keys()]
    for name, edit_bytes, oa in edit_items:
        if oa is None:
            open(f"{RESULTS}/{cfg_key}_{name}_{TS}.png", "wb").write(edit_bytes)
    images = [("baseline", base_bytes, r0.usage)] + edit_items
    print(f"[{cfg_key}] images generated at +{time.time()-t0:.1f}s; rating {len(images)}...", flush=True)

    # 2. Rate
    if ASSESS:
        rate_t0 = time.time()
        n_images = len(images)
        n_done = [0]
        n_done_lock = threading.Lock()

        def rate_entry(entry):
            name, png_bytes, oa_usage = entry
            t_img = time.time()
            result = rate_one_image(png_bytes, sex, side)
            dt = time.time() - t_img
            with n_done_lock:
                n_done[0] += 1
                done = n_done[0]
            snap = _r_snapshot()
            print(f"  [{cfg_key}/{name}] rated in {dt:.1f}s "
                  f"({done}/{n_images} imgs; "
                  f"{snap['calls_ok']} ok, {snap['retries']} retries, {snap['fails']} fails; "
                  f"avg call {snap['lat_avg']:.2f}s, max {snap['lat_max']:.1f}s)", flush=True)
            return (name, oa_usage, result)

        # Ticker thread: every 10s while rating, print a heartbeat with cumulative stats.
        stop_ticker = threading.Event()
        def ticker():
            while not stop_ticker.wait(10.0):
                snap = _r_snapshot()
                with n_done_lock:
                    done = n_done[0]
                print(f"  [{cfg_key}] +{time.time()-t0:.0f}s tick: "
                      f"{done}/{n_images} imgs done; "
                      f"{snap['calls_ok']} ok, {snap['retries']} retries, {snap['fails']} fails; "
                      f"avg call {snap['lat_avg']:.2f}s, max {snap['lat_max']:.1f}s", flush=True)
        ticker_thread = threading.Thread(target=ticker, daemon=True)
        ticker_thread.start()

        try:
            with ThreadPoolExecutor(max_workers=16) as pool:
                rated = list(pool.map(rate_entry, images))
        finally:
            stop_ticker.set()
            ticker_thread.join(timeout=1.0)

        rated_by_name = {name: (oa, stats) for (name, oa, stats) in rated}
        snap = _r_snapshot()
        print(f"[{cfg_key}] rating done at +{time.time()-t0:.1f}s "
              f"(rating took {time.time()-rate_t0:.1f}s; "
              f"{snap['calls_ok']} ok, {snap['retries']} retries, {snap['fails']} fails; "
              f"avg call {snap['lat_avg']:.2f}s, max {snap['lat_max']:.1f}s)", flush=True)
    else:
        rated_by_name = {name: (oa_usage, None) for (name, _bytes, oa_usage) in images}
        print(f"[{cfg_key}] ASSESS=0, skipping rating at +{time.time()-t0:.1f}s", flush=True)

    # 3. Build GRID — 3 cols × ceil(N/3) rows
    imgs = [Image.open(f"{RESULTS}/{cfg_key}_{n}_{TS}.png") for n in ORDER]
    W, H = imgs[0].size
    HEADER_H = 130; GAP = 20
    cols = 3
    rows = (len(ORDER) + cols - 1) // cols  # 16 / 3 = 6 rows
    try:
        font_label = ImageFont.truetype("arial.ttf", 36)
        font_stat = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font_label = ImageFont.load_default()
        font_stat = font_label
    cell_W, cell_H = W, H + HEADER_H
    grid = Image.new("RGB", (cell_W * cols + GAP * (cols - 1),
                             cell_H * rows + GAP * (rows - 1)), "white")
    draw = ImageDraw.Draw(grid)
    for i, (name, im) in enumerate(zip(ORDER, imgs)):
        r_, c_ = divmod(i, cols)
        x = c_ * (cell_W + GAP)
        y = r_ * (cell_H + GAP)
        draw.text((x + 20, y + 60), HEADERS[name], fill="black", font=font_label)
        if ASSESS:
            s = rated_by_name[name][1]
            pv, pl = s["person_valence"], s["person_loneliness"]
            line_p = (f"Valence={pv['mean']:.1f}[{pv['ci_lo']:.1f},{pv['ci_hi']:.1f}]  "
                      f"Loneliness={pl['mean']:.1f}[{pl['ci_lo']:.1f},{pl['ci_hi']:.1f}]")
            draw.text((x + 20, y + 105), line_p, fill="black", font=font_stat)
        grid.paste(im, (x, y + HEADER_H))
    small_grid = grid.resize((grid.width // 2, grid.height // 2), Image.LANCZOS)
    small_grid.save(f"{RESULTS}/grids/GRID_{cfg_key}_{TS}.jpg", "JPEG", quality=85, optimize=True)

    # 4. Per-config stats
    if ASSESS:
        with open(f"{RESULTS}/stats/stats_{cfg_key}_{TS}.txt", "w") as f:
            for name in ORDER:
                _, s = rated_by_name[name]
                f.write(f"--- {HEADERS[name]} ({name}) ---\n")
                for k in ("person_valence", "person_loneliness"):
                    d = s[k]
                    f.write(f"  {k}: mean={d['mean']:.2f}  sd={d['sd']:.2f}  "
                            f"95%CI=[{d['ci_lo']:.2f}, {d['ci_hi']:.2f}]  n={d['n']}\n")
                f.write("\n")

        # Raw per-call ratings: by_adj[adj][i] is the score for `adj` on call i.
        # Calls are aligned across adjectives within a scale, so column i across
        # the 10 valence (or 10 loneliness) adjectives is a single Gemini call.
        raw_dump = {
            "cfg_key":          cfg_key,
            "setting":          setting,
            "sex":              sex,
            "side":             side,
            "indoor":           indoor,
            "color":            color,
            "ts":               TS,
            "n_calls_per_scale": N_CALLS_PER_SCALE,
            "valence_items":    VALENCE_ITEMS,
            "loneliness_items": LONELINESS_ITEMS,
            "conditions": {
                name: {
                    "header":            HEADERS[name],
                    "by_adj_person":     rated_by_name[name][1]["by_adj_person"],
                    "person_valence":    rated_by_name[name][1]["person_valence"],
                    "person_loneliness": rated_by_name[name][1]["person_loneliness"],
                    "gemini_usage":      rated_by_name[name][1]["gemini_usage"],
                }
                for name in ORDER
            },
        }
        with open(f"{RESULTS}/raw/raw_{cfg_key}_{TS}.json", "w") as f:
            json.dump(raw_dump, f, indent=2)

        # Per-scene token + cost summary (printed and written to disk)
        cfg_oai_in = cfg_oai_out = 0
        cfg_gem = {"prompt_tokens": 0, "response_tokens": 0, "thinking_tokens": 0, "total_tokens": 0}
        for name in ORDER:
            oa, s = rated_by_name[name]
            cfg_oai_in  += getattr(oa, "input_tokens", 0) or 0
            cfg_oai_out += getattr(oa, "output_tokens", 0) or 0
            for k in cfg_gem: cfg_gem[k] += s["gemini_usage"][k]
        cfg_oai_cost = _oai_cost(cfg_oai_in, cfg_oai_out)
        cfg_gem_cost = _gem_cost(cfg_gem)
        cfg_total    = cfg_oai_cost + cfg_gem_cost
        print(f"[{cfg_key}] tokens: OAI in={cfg_oai_in} out={cfg_oai_out} "
              f"(${cfg_oai_cost:.3f}); Gem prompt={cfg_gem['prompt_tokens']} "
              f"resp={cfg_gem['response_tokens']} think={cfg_gem['thinking_tokens']} "
              f"(${cfg_gem_cost:.3f}); TOTAL ${cfg_total:.3f}", flush=True)
        with open(f"{RESULTS}/tokens/tokens_{cfg_key}_{TS}.txt", "w") as f:
            f.write(f"[OpenAI gpt-image-2]\n")
            f.write(f"  input_tokens:  {cfg_oai_in}\n")
            f.write(f"  output_tokens: {cfg_oai_out}\n")
            f.write(f"  cost: ${cfg_oai_cost:.4f} (in @ ${OAI_IMG_IN_PER_M}/M, out @ ${OAI_IMG_OUT_PER_M}/M)\n\n")
            f.write(f"[Gemini 2.5 Flash]\n")
            for k, v in cfg_gem.items(): f.write(f"  {k}: {v}\n")
            f.write(f"  cost: ${cfg_gem_cost:.4f} (in @ ${GEM_IN_PER_M}/M, out @ ${GEM_OUT_PER_M}/M)\n\n")
            f.write(f"TOTAL: ${cfg_total:.4f}\n")

    return rated_by_name


# ---------- Scene selection from command line ------------------------------
# Usage:
#   python pipeline.py              -> run all 6 scenes
#   python pipeline.py cafe         -> run only cafe (matches scene key prefix)
#   python pipeline.py university   -> run only university
#   python pipeline.py cafe park    -> run cafe and park
import sys
if len(sys.argv) > 1:
    requested = sys.argv[1:]
    SELECTED_CONFIGS = [c for c in CONFIGS if any(c[0].startswith(r) for r in requested)]
    if not SELECTED_CONFIGS:
        print(f"No scenes matched {requested}. Available scenes: {[c[0] for c in CONFIGS]}")
        sys.exit(1)
    print(f"Running {len(SELECTED_CONFIGS)} scene(s): {[c[0] for c in SELECTED_CONFIGS]}")
else:
    SELECTED_CONFIGS = CONFIGS
    print(f"Running all {len(SELECTED_CONFIGS)} scenes")

grand_oa_total = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
grand_gem_total = {"prompt_tokens": 0, "response_tokens": 0, "thinking_tokens": 0, "total_tokens": 0}

for run_idx in range(1, N_RUNS + 1):
    print(f"\n===== RUN {run_idx}/{N_RUNS} =====", flush=True)
    TS = datetime.now().strftime("%Y%m%d_%H%M%S")
    RESULTS = f"{PARENT}/run_{run_idx}"
    for sub in ("grids", "stats", "raw", "tokens"):
        os.makedirs(f"{RESULTS}/{sub}", exist_ok=True)

    all_results = {}
    for cfg in SELECTED_CONFIGS:
        all_results[cfg[0]] = run_one_config(cfg)

    # Aggregate tokens for THIS run, and accumulate into grand totals
    if ASSESS:
        oa_total = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        gem_total = {"prompt_tokens": 0, "response_tokens": 0, "thinking_tokens": 0, "total_tokens": 0}
        for cfg_key, rated_by_name in all_results.items():
            for name in ORDER:
                oa, s = rated_by_name[name]
                oa_total["input_tokens"] += getattr(oa, "input_tokens", 0) or 0
                oa_total["output_tokens"] += getattr(oa, "output_tokens", 0) or 0
                oa_total["total_tokens"] += getattr(oa, "total_tokens", 0) or 0
                for k in gem_total: gem_total[k] += s["gemini_usage"][k]
        for k in grand_oa_total:  grand_oa_total[k]  += oa_total[k]
        for k in grand_gem_total: grand_gem_total[k] += gem_total[k]
        gem_billed = gem_total["response_tokens"] + gem_total["thinking_tokens"]
        gem_cost = (gem_total["prompt_tokens"] / 1e6) * GEM_IN_PER_M + (gem_billed / 1e6) * GEM_OUT_PER_M

        with open(f"{RESULTS}/tokens/tokens_ALL_{TS}.txt", "w") as f:
            f.write(f"run={run_idx}/{N_RUNS}\n")
            f.write(f"completion_time_s={time.time()-t0:.2f}\n")
            f.write(f"configs={len(SELECTED_CONFIGS)}, images_per_config={len(ORDER)}\n")
            f.write(f"n_openai_calls={len(SELECTED_CONFIGS) * len(ORDER)}\n")
            f.write(f"n_gemini_calls={len(all_results) * len(ORDER) * 2 * N_CALLS_PER_SCALE}\n\n")
            f.write("[OpenAI gpt-image-2]\n")
            for k, v in oa_total.items(): f.write(f"  {k}: {v}\n")
            f.write("\n[Gemini 2.5 Flash]\n")
            for k, v in gem_total.items(): f.write(f"  {k}: {v}\n")
            f.write(f"\n[Gemini 2.5 Flash cost @ ${GEM_IN_PER_M}/M in, ${GEM_OUT_PER_M}/M out]\n")
            f.write(f"  TOTAL: ${gem_cost:.4f}\n")

        # Per-run master summary
        with open(f"{RESULTS}/stats/summary_ALL_{TS}.txt", "w") as f:
            f.write(f"run={run_idx}/{N_RUNS}\n")
            f.write(f"completion_time_s={time.time()-t0:.2f}\n\n")
            for metric_key, metric_label in [
                ("person_valence",    "PERSON × VALENCE"),
                ("person_loneliness", "PERSON × LONELINESS"),
            ]:
                f.write(f"== {metric_label} (mean) ==\n")
                f.write(f"{'condition':<28}" + "".join(f"{cfg[0]:>26}" for cfg in SELECTED_CONFIGS if cfg[0] in all_results) + "\n")
                for name in ORDER:
                    line = f"{HEADERS[name]:<28}"
                    for cfg in SELECTED_CONFIGS:
                        if cfg[0] not in all_results: continue
                        _, s = all_results[cfg[0]][name]
                        line += f"{s[metric_key]['mean']:>26.1f}"
                    f.write(line + "\n")
                f.write("\n")

# Grand totals across all runs
if ASSESS:
    grand_gem_billed = grand_gem_total["response_tokens"] + grand_gem_total["thinking_tokens"]
    grand_gem_cost = (grand_gem_total["prompt_tokens"] / 1e6) * GEM_IN_PER_M + (grand_gem_billed / 1e6) * GEM_OUT_PER_M
    grand_oa_cost = (grand_oa_total["input_tokens"] / 1e6) * OAI_IMG_IN_PER_M + (grand_oa_total["output_tokens"] / 1e6) * OAI_IMG_OUT_PER_M
    with open(f"{PARENT}/tokens_GRAND_TOTAL.txt", "w") as f:
        f.write(f"runs={N_RUNS}\n")
        f.write(f"completion_time_s={time.time()-t0:.2f}\n\n")
        f.write("[OpenAI gpt-image-2 — across all runs]\n")
        for k, v in grand_oa_total.items(): f.write(f"  {k}: {v}\n")
        f.write(f"  cost: ${grand_oa_cost:.4f}\n\n")
        f.write("[Gemini 2.5 Flash — across all runs]\n")
        for k, v in grand_gem_total.items(): f.write(f"  {k}: {v}\n")
        f.write(f"  cost: ${grand_gem_cost:.4f}\n\n")
        f.write(f"GRAND TOTAL: ${grand_oa_cost + grand_gem_cost:.4f}\n")
    print(f"[GRAND TOTAL] OAI ${grand_oa_cost:.3f} + Gem ${grand_gem_cost:.3f} = ${grand_oa_cost + grand_gem_cost:.3f}", flush=True)

print(f"[ALL DONE] {time.time()-t0:.1f}s across {N_RUNS} runs")