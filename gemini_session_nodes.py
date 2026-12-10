"""
ComfyUI Gemini Conversation Canvas
Multi-turn conversational image editing with Google Gemini.
"""

import os
import io
import copy
import json
import uuid
import numpy as np
from datetime import datetime, timezone

import torch
from PIL import Image

try:
    from filelock import FileLock
except ImportError:
    class FileLock:
        def __init__(self, lock_file, timeout=-1):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass

try:
    import folder_paths
except ImportError:
    folder_paths = None

# ---------------------------------------------------------------------------
# GEMINI SDK IMPORT
# ---------------------------------------------------------------------------
try:
    from google import genai
    from google.genai import types
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# ---------------------------------------------------------------------------
# CUSTOM TYPE - passes ComfyUI type-checking for session state
# ---------------------------------------------------------------------------

GEMINI_SESSION_TYPE = "GEMINI_SESSION"

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

MODELS = [
    "gemini-3-pro-image",
    "gemini-nano-banana-2.1",
    "gemini-3.1-flash-image",
    "gemini-2.5-flash-image",
    "gemini-3-pro-image-preview",      # legacy name, routed to gemini-3-pro-image
    "gemini-3.1-flash-image-preview",  # legacy name, routed to gemini-3.1-flash-image
]

# Retired-name aliases: kept in MODELS so saved workflows still validate, but the
# request goes to the stable ID.
MODEL_ALIASES = {
    "gemini-3-pro-image-preview": "gemini-3-pro-image",
    "gemini-3.1-flash-image-preview": "gemini-3.1-flash-image",
}

MODEL_RESOLUTIONS = {
    "gemini-3-pro-image": ["1K", "2K", "4K"],
    "gemini-nano-banana-2.1": ["1K", "2K", "4K"],
    "gemini-3.1-flash-image": ["512", "1K", "2K", "4K"],
    "gemini-2.5-flash-image": ["1K"],
}

ASPECT_RATIOS = ["auto", "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"]

ALL_RESOLUTIONS = ["1K", "2K", "4K", "512"]

CATEGORY = "Gemini Conversation Canvas"

# ---------------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------------

def _get_output_dir():
    if folder_paths:
        return folder_paths.get_output_directory()
    return os.path.join(os.path.dirname(__file__), "output")


def _sessions_dir():
    d = os.path.join(_get_output_dir(), "gemini_sessions")
    os.makedirs(d, exist_ok=True)
    return d


def _session_dir(session_name):
    raw = (session_name or "").strip()
    safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in raw).strip("_")
    if not safe:
        raise ValueError(
            "[Gemini Canvas] session_name cannot be empty or contain only punctuation."
        )
    base = os.path.realpath(_sessions_dir())
    d = os.path.realpath(os.path.join(base, safe))
    if os.path.commonpath([base, d]) != base or d == base:
        raise ValueError(f"[Gemini Canvas] Invalid session_name: {session_name!r}")
    os.makedirs(d, exist_ok=True)
    return d


def _resolve_turn_image_path(session_dir, entry):
    """Resolve a stored turn image path safely within session_dir.
    Accepts portable relative filenames (new format) and legacy absolute paths
    whose basename lives inside session_dir."""
    if not entry or not isinstance(entry, str):
        return None
    base = os.path.realpath(session_dir)
    name = os.path.basename(entry)
    candidate = os.path.realpath(os.path.join(base, name))
    if os.path.commonpath([base, candidate]) != base:
        return None
    if os.path.exists(candidate):
        return candidate
    return None


def _resolve_resolution(model, requested):
    """Fallback to highest supported resolution if model cannot produce requested size."""
    supported = MODEL_RESOLUTIONS.get(model, ["1K"])
    if requested in supported:
        return requested
    fallback = supported[-1]
    print(f"[Gemini Canvas] {model} doesn't support {requested}, falling back to {fallback}")
    return fallback


def _resolve_api_key(api_key_input=""):
    """Resolve API key: direct input > env var > file."""
    if api_key_input and api_key_input.strip():
        return api_key_input.strip()

    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    # Check for key file in ComfyUI root
    if folder_paths:
        root = getattr(folder_paths, "base_path", None) or os.path.dirname(
            folder_paths.get_output_directory()
        )
    else:
        root = os.path.dirname(__file__)
    key_file = os.path.join(root, "gemini_api_key.txt")
    if os.path.exists(key_file):
        with open(key_file, "r", encoding="utf-8") as f:
            file_key = f.read().strip()
        if file_key:
            return file_key

    raise ValueError(
        "[Gemini Canvas] No API key found. Provide one via:\n"
        "  1. The api_key input on the node\n"
        "  2. GEMINI_API_KEY environment variable\n"
        "  3. A gemini_api_key.txt file in your ComfyUI root directory"
    )


def _get_client(api_key, timeout_sec=120):
    if not HAS_GENAI:
        raise ImportError(
            "[Gemini Canvas] google-genai package not installed.\n"
            "Run: pip install google-genai"
        )
    http_options = types.HttpOptions(timeout=int(timeout_sec) * 1000)
    return genai.Client(api_key=api_key, http_options=http_options)


def _tensor_to_pil(tensor):
    """Convert ComfyUI IMAGE tensor (B,H,W,C float32 0-1) to PIL Image."""
    if tensor is None:
        return None
    if len(tensor.shape) == 4:
        tensor = tensor[0]  # Take first image from batch
    arr = (tensor.detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[-1] > 3:
        arr = arr[..., :3]
    return Image.fromarray(arr, "RGB")


def _pil_to_tensor(pil_img):
    """Convert PIL Image to ComfyUI IMAGE tensor (1,H,W,C float32 0-1)."""
    arr = np.array(pil_img.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _pil_to_bytes(pil_img, fmt="PNG"):
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    return buf.getvalue()


def _bytes_to_pil(data):
    return Image.open(io.BytesIO(data))


def _extract_image_and_text(response):
    """Extract final (non-thought) image bytes, text, and finish_reason safely."""
    image_data = None
    fallback_image = None
    text_parts = []
    finish_reason = None
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        cand = candidates[0]
        finish_reason = getattr(cand, "finish_reason", None)
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            is_thought = bool(getattr(part, "thought", False))
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                if is_thought:
                    fallback_image = inline.data
                else:
                    image_data = inline.data
            if getattr(part, "text", None) and not is_thought:
                text_parts.append(part.text)
    if image_data is None:
        image_data = fallback_image
    return image_data, "\n".join(text_parts), finish_reason


def _save_turn_image(session_dir, turn_index, image_bytes):
    filename = f"turn_{turn_index:03d}.png"
    path = os.path.join(session_dir, filename)
    pil = _bytes_to_pil(image_bytes)
    pil.save(path, "PNG")
    return filename


def _create_empty_session(session_name, model, api_key):
    return {
        "session_id": str(uuid.uuid4()),
        "session_name": session_name,
        "model": model,
        "history": [],
        "turn_images": [],
        "turn_texts": [],
        "turn_count": 0,
        "api_key": api_key,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def _save_session_to_disk(session):
    """Persist session metadata to disk. Images are already saved as PNGs."""
    sdir = _session_dir(session["session_name"])
    meta_file = os.path.join(sdir, "session.json")
    lock_file = meta_file + ".lock"

    # Save a copy without the api_key for security
    save_data = {k: v for k, v in session.items() if k != "api_key"}

    with FileLock(lock_file, timeout=10):
        tmp = meta_file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, meta_file)

    print(f"[Gemini Canvas] Session '{session['session_name']}' saved ({session['turn_count']} turns)")


def _load_session_from_disk(session_name, api_key):
    """Load session from disk."""
    sdir = _session_dir(session_name)
    meta_file = os.path.join(sdir, "session.json")
    lock_file = meta_file + ".lock"

    if not os.path.exists(meta_file):
        raise FileNotFoundError(
            f"[Gemini Canvas] No saved session found: '{session_name}'\n"
            f"Expected at: {meta_file}"
        )

    with FileLock(lock_file, timeout=10):
        with open(meta_file, "r", encoding="utf-8") as f:
            session = json.load(f)

    session["api_key"] = api_key
    print(f"[Gemini Canvas] Loaded session '{session_name}' ({session['turn_count']} turns)")
    return session


def _rebuild_chat(session, timeout_sec=120):
    """Rebuild a Gemini Chat object from serialized history."""
    client = _get_client(session["api_key"], timeout_sec=timeout_sec)

    # Deserialize history back to Content objects
    history = []
    for item in session["history"]:
        history.append(types.Content.model_validate(item))

    chat = client.chats.create(
        model=MODEL_ALIASES.get(session["model"], session["model"]),
        config=types.GenerateContentConfig(
            response_modalities=["TEXT", "IMAGE"],
        ),
        history=history,
    )
    return chat, client


# ============================================================================
# NODE 1: GEMINI SESSION START
# ============================================================================

class GeminiSessionStart:
    """Creates a new Gemini conversation and generates the initial image."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Text prompt for the initial image generation",
                }),
                "session_name": ("STRING", {
                    "default": "my_session",
                    "tooltip": "Name for saving/loading this session",
                }),
                "model": (MODELS, {
                    "default": MODELS[0],
                    "tooltip": "Gemini model to use for image generation",
                }),
                "aspect_ratio": (ASPECT_RATIOS, {
                    "default": "1:1",
                    "tooltip": "Aspect ratio for generated images",
                }),
                "resolution": (ALL_RESOLUTIONS, {
                    "default": "2K",
                    "tooltip": "Output resolution (512, 1K, 2K, 4K; falls back if unsupported by model)",
                }),
            },
            "optional": {
                "input_image": ("IMAGE", {
                    "tooltip": "Optional input image for image-to-image editing",
                }),
                "api_key": ("STRING", {
                    "default": "",
                    "tooltip": "Google AI API key. Falls back to GEMINI_API_KEY env var or gemini_api_key.txt",
                }),
                "timeout_sec": ("INT", {
                    "default": 120,
                    "min": 10,
                    "max": 600,
                    "tooltip": "HTTP timeout (seconds) for the Gemini API call. Default 120s.",
                }),
            },
        }

    RETURN_TYPES = (GEMINI_SESSION_TYPE, "IMAGE", "STRING", "INT")
    RETURN_NAMES = ("session", "image", "text", "turn_count")
    FUNCTION = "start_session"
    CATEGORY = CATEGORY

    def start_session(self, prompt, session_name, model, aspect_ratio, resolution="2K",
                      input_image=None, api_key="", timeout_sec=120):

        resolved_key = _resolve_api_key(api_key)
        client = _get_client(resolved_key, timeout_sec=timeout_sec)
        model = MODEL_ALIASES.get(model, model)
        actual_resolution = _resolve_resolution(model, resolution)
        sdir = _session_dir(session_name)
        session = _create_empty_session(session_name, model, resolved_key)

        # Build message parts
        message_parts = []

        if input_image is not None:
            pil_img = _tensor_to_pil(input_image)
            img_bytes = _pil_to_bytes(pil_img)
            message_parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/png"))

        message_parts.append(prompt)

        # Build image config -- omit aspect_ratio when set to "auto"
        image_config_kwargs = {"image_size": actual_resolution}
        if aspect_ratio != "auto":
            image_config_kwargs["aspect_ratio"] = aspect_ratio

        # Create chat and send first message
        chat = client.chats.create(
            model=model,
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"],
                image_config=types.ImageConfig(**image_config_kwargs),
            ),
        )

        print(f"[Gemini Canvas] Starting new session '{session_name}' with model {model} @ {actual_resolution}")
        try:
            response = chat.send_message(message_parts)
        except Exception as e:
            raise RuntimeError(f"[Gemini Canvas] API error starting session ({model}): {e}") from e

        # Extract results
        image_bytes, response_text, finish_reason = _extract_image_and_text(response)

        if image_bytes is None:
            reason_note = f" (finish_reason={finish_reason})" if finish_reason else ""
            raise RuntimeError(
                f"[Gemini Canvas] No image generated{reason_note}. Model response: {response_text}\n"
                "Try rephrasing your prompt or check content safety filters."
            )

        # Save turn image to disk (portable filename relative to session dir)
        turn_filename = _save_turn_image(sdir, 0, image_bytes)

        # Serialize chat history with mode="json" so raw image bytes are base64-encoded
        history = chat.get_history()
        session["history"] = [c.model_dump(mode="json", exclude_none=True) for c in history]
        session["turn_images"] = [turn_filename]
        session["turn_texts"] = [response_text]
        session["turn_count"] = 1
        session["updated_at"] = datetime.now(timezone.utc).isoformat()

        # Convert to ComfyUI tensor
        output_pil = _bytes_to_pil(image_bytes)
        output_tensor = _pil_to_tensor(output_pil)

        print(f"[Gemini Canvas] Turn 0 complete. Image: {output_pil.size[0]}x{output_pil.size[1]}")
        if response_text:
            print(f"[Gemini Canvas] Response: {response_text[:100]}{'...' if len(response_text) > 100 else ''}")

        return (session, output_tensor, response_text, 1)


# ============================================================================
# NODE 2: GEMINI EDIT TURN
# ============================================================================

class GeminiEditTurn:
    """Sends an edit instruction to an existing Gemini conversation."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "session": (GEMINI_SESSION_TYPE, {
                    "forceInput": True,
                    "tooltip": "Gemini session from Session Start or previous Edit Turn",
                }),
                "instruction": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Natural language edit instruction (e.g. 'add rain to the scene')",
                }),
            },
            "optional": {
                "reference_image": ("IMAGE", {
                    "tooltip": "Optional reference image to include with the edit instruction",
                }),
                "aspect_ratio": (ASPECT_RATIOS, {
                    "default": "1:1",
                    "tooltip": "Aspect ratio (can change between turns)",
                }),
                "resolution": (ALL_RESOLUTIONS, {
                    "default": "2K",
                    "tooltip": "Output resolution (can change between turns; falls back if unsupported)",
                }),
                "timeout_sec": ("INT", {
                    "default": 120,
                    "min": 10,
                    "max": 600,
                    "tooltip": "HTTP timeout (seconds) for the Gemini API call. Default 120s.",
                }),
            },
        }

    RETURN_TYPES = (GEMINI_SESSION_TYPE, "IMAGE", "STRING", "INT")
    RETURN_NAMES = ("session", "image", "text", "turn_count")
    FUNCTION = "edit_turn"
    CATEGORY = CATEGORY

    def edit_turn(self, session, instruction, reference_image=None, aspect_ratio="1:1",
                  resolution="2K", timeout_sec=120):
        if not isinstance(session, dict) or "history" not in session:
            raise ValueError("[Gemini Canvas] Invalid session input. Connect a Session Start or Load node.")

        # Deep-copy session so branching edit turns never corrupt upstream cached state
        next_session = copy.deepcopy(session)
        resolved_model = MODEL_ALIASES.get(next_session["model"], next_session["model"])
        next_session["model"] = resolved_model
        actual_resolution = _resolve_resolution(resolved_model, resolution)

        chat, _client = _rebuild_chat(next_session, timeout_sec=timeout_sec)
        sdir = _session_dir(next_session["session_name"])
        turn_index = next_session["turn_count"]

        # Build message parts
        message_parts = []

        if reference_image is not None:
            pil_img = _tensor_to_pil(reference_image)
            img_bytes = _pil_to_bytes(pil_img)
            message_parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/png"))

        message_parts.append(instruction)

        print(f"[Gemini Canvas] Turn {turn_index}: \"{instruction[:80]}{'...' if len(instruction) > 80 else ''}\"")

        # Build image config -- omit aspect_ratio when set to "auto"
        image_config_kwargs = {"image_size": actual_resolution}
        if aspect_ratio != "auto":
            image_config_kwargs["aspect_ratio"] = aspect_ratio

        try:
            response = chat.send_message(
                message_parts,
                config=types.GenerateContentConfig(
                    response_modalities=["TEXT", "IMAGE"],
                    image_config=types.ImageConfig(**image_config_kwargs),
                ),
            )
        except Exception as e:
            raise RuntimeError(
                f"[Gemini Canvas] API error on turn {turn_index} ({resolved_model}): {e}"
            ) from e

        # Extract results
        image_bytes, response_text, finish_reason = _extract_image_and_text(response)

        if image_bytes is None:
            reason_note = f" (finish_reason={finish_reason})" if finish_reason else ""
            raise RuntimeError(
                f"[Gemini Canvas] No image generated on turn {turn_index}{reason_note}. "
                f"Model response: {response_text}\n"
                "Try rephrasing your instruction or check content safety filters."
            )

        # Save turn image (portable filename relative to session dir)
        turn_filename = _save_turn_image(sdir, turn_index, image_bytes)

        # Update copied session
        history = chat.get_history()
        next_session["history"] = [c.model_dump(mode="json", exclude_none=True) for c in history]
        next_session["turn_images"].append(turn_filename)
        next_session["turn_texts"].append(response_text)
        next_session["turn_count"] = turn_index + 1
        next_session["updated_at"] = datetime.now(timezone.utc).isoformat()

        # Convert to tensor
        output_pil = _bytes_to_pil(image_bytes)
        output_tensor = _pil_to_tensor(output_pil)

        print(f"[Gemini Canvas] Turn {turn_index} complete. Image: {output_pil.size[0]}x{output_pil.size[1]}")
        if response_text:
            print(f"[Gemini Canvas] Response: {response_text[:100]}{'...' if len(response_text) > 100 else ''}")

        return (next_session, output_tensor, response_text, turn_index + 1)


# ============================================================================
# NODE 3: GEMINI SESSION SAVE
# ============================================================================

class GeminiSessionSave:
    """Persists a Gemini conversation session to disk."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "session": (GEMINI_SESSION_TYPE, {
                    "forceInput": True,
                    "tooltip": "Gemini session to save",
                }),
            },
        }

    RETURN_TYPES = (GEMINI_SESSION_TYPE,)
    RETURN_NAMES = ("session",)
    FUNCTION = "save_session"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def save_session(self, session):
        if not isinstance(session, dict) or "session_name" not in session:
            raise ValueError("[Gemini Canvas] Invalid session input.")
        _save_session_to_disk(session)
        return (session,)


# ============================================================================
# NODE 4: GEMINI SESSION LOAD
# ============================================================================

class GeminiSessionLoad:
    """Loads a previously saved Gemini conversation session from disk."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "session_name": ("STRING", {
                    "default": "",
                    "tooltip": "Name of the saved session to load (folder name under output/gemini_sessions/)",
                }),
            },
            "optional": {
                "api_key": ("STRING", {
                    "default": "",
                    "tooltip": "Google AI API key (needed to resume the conversation)",
                }),
            },
        }

    RETURN_TYPES = (GEMINI_SESSION_TYPE, "IMAGE", "STRING", "INT")
    RETURN_NAMES = ("session", "last_image", "last_text", "turn_count")
    FUNCTION = "load_session"
    CATEGORY = CATEGORY

    @classmethod
    def VALIDATE_INPUTS(s, session_name, api_key=""):
        return True

    def load_session(self, session_name, api_key=""):
        resolved_key = _resolve_api_key(api_key)
        session = _load_session_from_disk(session_name, resolved_key)
        sdir = _session_dir(session.get("session_name", session_name))

        # Load the last turn image as tensor (confined to session dir)
        last_tensor = None
        if session.get("turn_images"):
            last_path = _resolve_turn_image_path(sdir, session["turn_images"][-1])
            if last_path:
                pil_img = Image.open(last_path).convert("RGB")
                last_tensor = _pil_to_tensor(pil_img)

        if last_tensor is None:
            # Return a 64x64 black placeholder if no images
            last_tensor = torch.zeros(1, 64, 64, 3, dtype=torch.float32)

        last_text = session["turn_texts"][-1] if session.get("turn_texts") else ""

        return (session, last_tensor, last_text, session["turn_count"])


# ============================================================================
# NODE 5: GEMINI SESSION GALLERY
# ============================================================================

class GeminiSessionGallery:
    """Outputs all turn images from a session as a batch for preview."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "session": (GEMINI_SESSION_TYPE, {
                    "forceInput": True,
                    "tooltip": "Gemini session to display all turns from",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "INT")
    RETURN_NAMES = ("images", "turn_log", "turn_count")
    FUNCTION = "gallery"
    CATEGORY = CATEGORY

    def gallery(self, session):
        if not isinstance(session, dict) or "turn_images" not in session:
            raise ValueError("[Gemini Canvas] Invalid session input.")

        sdir = _session_dir(session["session_name"])
        tensors = []
        max_h, max_w = 0, 0

        # First pass: load all images safely within session dir and find max dimensions
        pil_images = []
        for entry in session["turn_images"]:
            path = _resolve_turn_image_path(sdir, entry)
            if path:
                pil = Image.open(path).convert("RGB")
                pil_images.append(pil)
                max_h = max(max_h, pil.size[1])
                max_w = max(max_w, pil.size[0])

        if not pil_images:
            empty = torch.zeros(1, 64, 64, 3, dtype=torch.float32)
            return (empty, "(no images)", 0)

        # Second pass: pad all images to same size and convert to tensors
        for pil in pil_images:
            if pil.size != (max_w, max_h):
                padded = Image.new("RGB", (max_w, max_h), (0, 0, 0))
                padded.paste(pil, (0, 0))
                pil = padded
            tensors.append(_pil_to_tensor(pil))

        batch = torch.cat(tensors, dim=0)

        # Build turn log
        log_lines = []
        for i, text in enumerate(session.get("turn_texts", [])):
            preview = text[:120] + "..." if len(text) > 120 else text
            log_lines.append(f"Turn {i}: {preview}")
        turn_log = "\n".join(log_lines) if log_lines else "(no turns)"

        print(f"[Gemini Canvas] Gallery: {len(pil_images)} turns")
        return (batch, turn_log, session["turn_count"])


# ============================================================================
# MAPPINGS
# ============================================================================

NODE_CLASS_MAPPINGS = {
    "GeminiSessionStart": GeminiSessionStart,
    "GeminiEditTurn": GeminiEditTurn,
    "GeminiSessionSave": GeminiSessionSave,
    "GeminiSessionLoad": GeminiSessionLoad,
    "GeminiSessionGallery": GeminiSessionGallery,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GeminiSessionStart": "🎬 Gemini Session (Start)",
    "GeminiEditTurn": "✏️ Gemini Edit Turn",
    "GeminiSessionSave": "💾 Gemini Session (Save)",
    "GeminiSessionLoad": "📂 Gemini Session (Load)",
    "GeminiSessionGallery": "🖼️ Gemini Session Gallery",
}
