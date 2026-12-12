#!/usr/bin/env python3
import hashlib
import importlib
import importlib.metadata
import inspect
import os
import shlex
import sys
import zipfile
from typing import Any, Dict, List, Optional, Tuple


REQUIRED_PACKAGES = (
    ("openai", "openai"),
    ("python-docx", "docx"),
)

# DOCX is a ZIP-based OOXML package. Legacy .doc files and encrypted/protected
# Office documents use the OLE Compound File container instead.
OLE_COMPOUND_FILE_SIGNATURE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
OLE_DIAGNOSTIC_MARKERS = (
    "DRMEncryptedDataSpace",
    "StrongEncryptionDataSpace",
    "EncryptedPackage",
    "EncryptionInfo",
    "WordDocument",
    "0Table",
    "1Table",
    "MSIP_Label_",
    "Microsoft.InformationProtection",
)


class InputFileFormatError(RuntimeError):
    """Raised when an input file exists but is not usable in its claimed format."""


def _pip_install_command() -> str:
    """Return an install command that targets this exact Python environment."""
    packages = " ".join(distribution for distribution, _ in REQUIRED_PACKAGES)
    python_executable = shlex.quote(sys.executable)
    return f"{python_executable} -m pip install --upgrade {packages}"


def _distribution_version(distribution_name: str) -> str:
    """Return an installed distribution version without importing the package."""
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return "ei asennettu"


def _print_dependency_repair(reason: str, details: List[str]) -> None:
    """Print one actionable repair command for dependency problems and exit."""
    print(f"Virhe: {reason}", file=sys.stderr)
    for detail in details:
        print(f"  - {detail}", file=sys.stderr)
    print("\nAsenna tai päivitä kaikki tarvittavat paketit tällä komennolla:", file=sys.stderr)
    print(f"  {_pip_install_command()}", file=sys.stderr)
    print("\nAja sen jälkeen ohjelma uudelleen samassa virtuaaliympäristössä.", file=sys.stderr)
    sys.exit(1)


def _load_third_party_dependencies():
    """Import every non-standard-library dependency and report all failures at once."""
    modules: Dict[str, Any] = {}
    failures: List[str] = []

    for distribution_name, module_name in REQUIRED_PACKAGES:
        try:
            modules[module_name] = importlib.import_module(module_name)
        except Exception as error:
            version = _distribution_version(distribution_name)
            failures.append(
                f"{distribution_name} ({version}): {error.__class__.__name__}: {error}"
            )

    if failures:
        _print_dependency_repair(
            "yksi tai useampi Python-riippuvuus puuttuu tai on rikki.",
            failures,
        )

    openai_module = modules["openai"]
    docx_module = modules["docx"]

    try:
        openai_class = openai_module.OpenAI
        not_found_error = openai_module.NotFoundError
        document_class = docx_module.Document
    except AttributeError as error:
        _print_dependency_repair(
            "asennettu kirjasto ei tarjoa ohjelman tarvitsemaa rajapintaa.",
            [str(error)],
        )

    return document_class, not_found_error, openai_class


def _verify_openai_sdk(openai_class) -> None:
    """Ensure the installed SDK supports GPT-5.6 explicit prompt-cache options."""
    version = _distribution_version("openai")
    probe_client = None

    try:
        # A dummy key is enough for local interface inspection; no API request is sent.
        probe_client = openai_class(api_key="sk-dependency-interface-check")
        create_signature = inspect.signature(probe_client.responses.create)
        parameters = create_signature.parameters
        accepts_arbitrary_keywords = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        supports_cache_options = (
            "prompt_cache_options" in parameters or accepts_arbitrary_keywords
        )
    except Exception as error:
        _print_dependency_repair(
            f"openai SDK:n Responses API -rajapintaa ei voitu tarkistaa (versio {version}).",
            [f"{error.__class__.__name__}: {error}"],
        )
    finally:
        if probe_client is not None:
            try:
                probe_client.close()
            except Exception:
                pass

    if not supports_cache_options:
        _print_dependency_repair(
            f"openai SDK on liian vanha (asennettu versio {version}).",
            [
                "Responses.create() ei tunne prompt_cache_options-parametria, "
                "jota GPT-5.6:n eksplisiittinen prompt caching tarvitsee."
            ],
        )


Document, NotFoundError, OpenAI = _load_third_party_dependencies()
_verify_openai_sdk(OpenAI)
OPENAI_SDK_VERSION = _distribution_version("openai")
PYTHON_DOCX_VERSION = _distribution_version("python-docx")

# Default model. Precedence is:
#   1) --model=MODEL / --model MODEL
#   2) OPENAI_MODEL environment variable
#   3) DEFAULT_MODEL
DEFAULT_MODEL = "gpt-5.6-sol"
MODEL = os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)

# GPT-6.1 Astra remains an opt-in placeholder, not a documented API model ID.
# GPT-6.2 and GPT-6.3 Astra are published API models.
PREVIEW_ASTRA_MODELS = (
    "gpt-6.1-astra",
)
# Keep expensive Astra variants out of MODEL_FALLBACKS.
SELECTABLE_MODELS = (
    DEFAULT_MODEL,
    "gpt-6-astra",
    *PREVIEW_ASTRA_MODELS,
    "gpt-6.2-astra",
    "gpt-6.3-astra",
)

# Ordered fallbacks. The explicitly/default requested MODEL is always tried first.
# If it is unavailable, these are tried in order (duplicates are removed).
# Astra is intentionally not an automatic fallback from Sol because it is a
# substantially more expensive model; select it explicitly with --model
# or the optional --select-model picker.
MODEL_FALLBACKS = [
    "gpt-5.6-sol",
    "gpt-5.6",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
    "gpt-5.5",
    "gpt-5.4",
    "gpt-5.2",
    "gpt-4",
]

# Preserve the proven per-request limit and continuation count for GPT-5.6
# and any other model without an explicitly configured response budget.
DEFAULT_MAX_OUTPUT_TOKENS = 4000
DEFAULT_MAX_AUTO_FOLLOWUPS = 10

# Released GPT-6 Astra models can produce longer answers per call. Bound
# automatic continuations so a single analysis still has a similar total cap.
ASTRA_MODEL_IDS = frozenset(("gpt-6-astra", "gpt-6.2-astra", "gpt-6.3-astra"))
ASTRA_MAX_OUTPUT_TOKENS = 16000
ASTRA_MAX_AUTO_FOLLOWUPS = 2

# If output approaches the active model's per-request limit, assume it may
# have hit the ceiling when no explicit incomplete reason is available.
CONTINUE_THRESHOLD_TOKENS = 50

# Hard limit for how many files can be sent at once.
MAX_INPUT_FILES = 10

# A short visible tail helps a continuation resume at the correct seam.
FOLLOWUP_TAIL_CHARS = 256

# GPT-5.6 currently supports only a 30-minute explicit-cache minimum TTL.
PROMPT_CACHE_TTL = "30m"
CACHE_KEY_VERSION = "editor-v2"

# Models before GPT-5.6 that support 24-hour extended prompt-cache retention.
LEGACY_EXTENDED_CACHE_PREFIXES = (
    "gpt-5.5",
    "gpt-5.4",
    "gpt-5.2",
)

EDITOR_INSTRUCTIONS = (
    "Toimi kokeneena kaunokirjallisuuden kustannustoimittajana. "
    "Analysoi vain annettua aineistoa äläkä täytä sen aukkoja oletuksilla. "
    "Word-tiedostojen osat on merkitty muodossa [HEADING_1 #N: otsikko] ja "
    "varsinaiset luvut muodossa [CHAPTER_HEADING_2 #N: otsikko]. Käytä "
    "CHAPTER_HEADING_2-merkintöjä lukujen tunnistamiseen, ellei käyttäjä toisin määrää. "
    "Ankkuroi jokainen keskeinen tekstistä johdettu diagnoosi luvun tai jakson otsikkoon, "
    "tunnistettavaan kohtaukseen tai lyhyeen sitaattiin; yksi hyvä ankkuri väitettä kohti riittää. "
    "Erota tekstihavainto ja kehitysehdotus toisistaan. Jos väitettä ei voi varmistaa aineistosta, "
    "sano se eksplisiittisesti. Vältä yleisiä kustannustoimittajakliseitä, tarpeetonta toistoa ja "
    "pitkiä sitaatteja. Tee pyydetyt numeeriset laskelmat annetusta aineistosta ja kerro tarvittaessa "
    "laskentatapa lyhyesti. Noudata käyttäjän pyytämää vastausformaattia täsmällisesti; jos käyttäjä "
    "pyytää tiukkaa formaattia, palauta vain pyydetty sisältö ilman johdantoa tai jälkisanoja. "
    "Pyydä täsmennystä vain, jos tehtävää ei voi muuten suorittaa."
)


def clean_text(s: str) -> str:
    """Remove illegal surrogates and force UTF-8-compatible text."""
    return s.encode("utf-8", errors="ignore").decode("utf-8")


def _create_openai_client():
    """Create the real API client with a clear error if the API key is missing."""
    if not os.environ.get("OPENAI_API_KEY"):
        print("Virhe: OPENAI_API_KEY-ympäristömuuttuja puuttuu.", file=sys.stderr)
        print('Aseta se esimerkiksi: export OPENAI_API_KEY="sk-..."', file=sys.stderr)
        sys.exit(1)
    return OpenAI()


client = _create_openai_client()
ACTIVE_MODEL: Optional[str] = None


def _scan_binary_markers(path: str, markers: Tuple[str, ...]) -> List[str]:
    """Find ASCII or UTF-16LE marker strings without loading the whole file."""
    encoded: Dict[str, Tuple[bytes, bytes]] = {
        marker: (marker.encode("ascii"), marker.encode("utf-16le"))
        for marker in markers
    }
    max_marker_bytes = max(
        len(candidate)
        for candidates in encoded.values()
        for candidate in candidates
    )
    overlap = max_marker_bytes - 1
    remaining = set(markers)
    found: List[str] = []
    tail = b""

    with open(path, "rb") as file_handle:
        while remaining:
            chunk = file_handle.read(1024 * 1024)
            if not chunk:
                break

            data = tail + chunk
            for marker in list(remaining):
                if any(candidate in data for candidate in encoded[marker]):
                    found.append(marker)
                    remaining.remove(marker)

            if overlap:
                tail = data[-overlap:]

    return found


def _diagnose_non_zip_docx(path: str) -> str:
    """Explain why a .docx file is not a normal ZIP-based OOXML package."""
    with open(path, "rb") as file_handle:
        signature = file_handle.read(len(OLE_COMPOUND_FILE_SIGNATURE))

    if signature != OLE_COMPOUND_FILE_SIGNATURE:
        return (
            f"Tiedosto '{path}' ei ole kelvollinen DOCX/OOXML-paketti. "
            "DOCX-tiedoston pitää olla ZIP-pohjainen OOXML-tiedosto. "
            "Tiedosto voi olla vioittunut tai sen tiedostopääte voi olla väärä."
        )

    markers = set(_scan_binary_markers(path, OLE_DIAGNOSTIC_MARKERS))

    if (
        "DRMEncryptedDataSpace" in markers
        or "MSIP_Label_" in markers
        or "Microsoft.InformationProtection" in markers
    ):
        return (
            f"Tiedosto '{path}' on Microsoft Rights Management (IRM) -suojattu "
            "Office-tiedosto. Tällainen suojaus syntyy esimerkiksi silloin, kun "
            "Word-dokumenttiin on liitetty salaava Microsoft Purview sensitivity "
            "label. python-docx ei pysty avaamaan salattua sisältöä. Poista Wordissa "
            "Sensitivity/Protection-suojaus ja tallenna tiedosto uudelleen tavallisena "
            ".docx-tiedostona."
        )

    if "StrongEncryptionDataSpace" in markers or "EncryptionInfo" in markers:
        return (
            f"Tiedosto '{path}' on salattu Office-dokumentti, esimerkiksi "
            "salasanalla suojattu DOCX. python-docx ei pysty avaamaan salattua "
            "pakettia. Poista Wordissa salaus/salasanasuojaus ja tallenna tiedosto "
            "uudelleen tavallisena .docx-tiedostona."
        )

    if "WordDocument" in markers or "0Table" in markers or "1Table" in markers:
        return (
            f"Tiedosto '{path}' näyttää vanhan Word 97-2003 -muodon .doc-tiedostolta, "
            "vaikka sen nimi päättyy .docx. editoi.py tukee Word-tiedostoista vain "
            "nykyistä .docx-muotoa. Avaa tiedosto Wordissa ja tallenna se muodossa "
            "'Word Document (*.docx)'."
        )

    if "EncryptedPackage" in markers:
        return (
            f"Tiedosto '{path}' sisältää salatun Office-paketin. Se voi olla "
            "Rights Management / sensitivity label -suojattu tai muuten salattu "
            "DOCX. python-docx ei voi avata sitä ennen suojauksen poistamista. "
            "Poista Wordissa Sensitivity/Protection tai muu salaus ja tallenna "
            "tiedosto uudelleen tavallisena .docx-tiedostona."
        )

    return (
        f"Tiedosto '{path}' on OLE Compound File eikä tavallinen ZIP-pohjainen "
        "DOCX. Se voi olla vanha .doc-tiedosto tai suojattu/salattu Office-dokumentti. "
        "Avaa tiedosto Wordissa, poista mahdollinen Sensitivity/Protection-suojaus "
        "ja tallenna se uudelleen muodossa 'Word Document (*.docx)'."
    )


def _validate_docx_package(path: str) -> None:
    """Reject unsupported, encrypted, mislabeled, or malformed DOCX inputs early."""
    if not zipfile.is_zipfile(path):
        raise InputFileFormatError(_diagnose_non_zip_docx(path))

    try:
        with zipfile.ZipFile(path, "r") as archive:
            members = set(archive.namelist())
    except (OSError, zipfile.BadZipFile) as error:
        raise InputFileFormatError(
            f"Tiedosto '{path}' näyttää ZIP-paketilta, mutta sitä ei voi lukea "
            f"luotettavasti ({error.__class__.__name__}: {error}). "
            "Tiedosto voi olla vioittunut."
        ) from error

    if "[Content_Types].xml" not in members:
        raise InputFileFormatError(
            f"Tiedosto '{path}' on ZIP-tiedosto, mutta ei kelvollinen Office "
            "Open XML -paketti: [Content_Types].xml puuttuu."
        )

    if "word/document.xml" not in members:
        if any(member.startswith("xl/") for member in members):
            detected = "Excel-työkirjalta"
        elif any(member.startswith("ppt/") for member in members):
            detected = "PowerPoint-esitykseltä"
        else:
            detected = "muulta OOXML-paketilta"

        raise InputFileFormatError(
            f"Tiedosto '{path}' ei sisällä Word-dokumentin word/document.xml-osaa "
            f"ja näyttää {detected}. editoi.py tarvitsee Word-tiedostoksi aidon .docx:n."
        )


def _style_name_and_id(paragraph) -> Tuple[str, str]:
    """Return a paragraph's style name and style id defensively."""
    style = getattr(paragraph, "style", None)
    if not style:
        return "", ""
    return (getattr(style, "name", "") or "", getattr(style, "style_id", "") or "")


def _heading_level(paragraph) -> Optional[int]:
    """Detect Word Heading 1 / Heading 2 styles, including Finnish names."""
    style_name, style_id = _style_name_and_id(paragraph)
    normalized = f"{style_name} {style_id}".strip().lower().replace("_", " ").replace("-", " ")

    heading_1_markers = ("heading 1", "heading1", "otsikko 1", "otsikko1")
    heading_2_markers = ("heading 2", "heading2", "otsikko 2", "otsikko2")

    if any(marker in normalized for marker in heading_1_markers):
        return 1
    if any(marker in normalized for marker in heading_2_markers):
        return 2
    return None


def load_docx_as_text(path: str) -> str:
    """Load DOCX as text while preserving Heading 1 and Heading 2 markers."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    _validate_docx_package(path)

    try:
        doc = Document(path)
    except Exception as error:
        raise InputFileFormatError(
            f"Tiedosto '{path}' näyttää rakenteeltaan DOCX-paketilta, mutta "
            "python-docx ei saanut sitä avattua. Tiedosto voi olla vioittunut tai "
            "sisältää rakenteen, jota python-docx ei tue. "
            f"Taustavirhe: {error.__class__.__name__}: {error}"
        ) from error
    paragraphs: List[str] = []
    heading_1_count = 0
    heading_2_count = 0

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue

        level = _heading_level(paragraph)
        if level == 1:
            heading_1_count += 1
            paragraphs.append(f"[HEADING_1 #{heading_1_count}: {text}]")
        elif level == 2:
            heading_2_count += 1
            paragraphs.append(f"[CHAPTER_HEADING_2 #{heading_2_count}: {text}]")
        else:
            paragraphs.append(text)

    missing_heading_levels: List[str] = []
    if heading_1_count == 0:
        missing_heading_levels.append("Heading 1 / Otsikko 1")
    if heading_2_count == 0:
        missing_heading_levels.append("Heading 2 / Otsikko 2")

    if missing_heading_levels:
        missing_text = " ja ".join(missing_heading_levels)
        print(
            f"WARNING: Tiedostosta '{path}' ei löytynyt lainkaan tyylejä: "
            f"{missing_text}. editoi.py odottaa Word-dokumentilta sekä Heading 1- "
            "että Heading 2 -rakennetta. Tiedosto ladataan silti, mutta osioiden "
            "ja lukujen tunnistus voi jäädä puutteelliseksi.",
            file=sys.stderr,
        )

    return "\n\n".join(paragraphs)


def load_text_file(path: str) -> str:
    """Load a non-DOCX file as UTF-8 text."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as file_handle:
        return file_handle.read()


def load_manuscript(path: str) -> str:
    """Load DOCX with python-docx and other files as raw UTF-8 text."""
    _, extension = os.path.splitext(path.lower())
    if extension == ".docx":
        return load_docx_as_text(path)
    if extension == ".doc":
        raise InputFileFormatError(
            f"Tiedosto '{path}' käyttää vanhaa Word 97-2003 .doc -muotoa. "
            "editoi.py tukee Word-tiedostoista vain .docx-muotoa. "
            "Avaa tiedosto Wordissa ja tallenna se muodossa 'Word Document (*.docx)'."
        )
    return load_text_file(path)


def build_multi_file_payload(paths: List[str]) -> str:
    """Combine files into one stable text payload with explicit boundaries."""
    chunks: List[str] = []
    for path in paths:
        filename = os.path.basename(path)
        text = load_manuscript(path)
        chunks.append(f"=== FILE: {filename} ===\n{text}\n=== END FILE: {filename} ===")
    return "\n\n".join(chunks)


def build_static_material(book_text: str) -> str:
    """Build the exact reusable user-message prefix placed before each task."""
    return (
        "Tässä on käsikirjoitukseni / analyysiaineistoni tiedostoina. "
        "Pidä mielessä tiedostorajaukset ja viittaa tarvittaessa FILE-nimiin.\n\n"
        "=== ALKU ===\n"
        f"{book_text}\n"
        "=== LOPPU ==="
    )


def make_prompt_cache_key(instructions: str, static_material: str) -> str:
    """
    Create a stable local routing key for an exact reusable prompt prefix.

    OpenAI does not return a cache GUID. The service combines this key with its
    own exact-prefix hash. If the instructions or any input file changes, this
    SHA-256 value changes automatically.
    """
    cache_identity = (
        CACHE_KEY_VERSION.encode("utf-8")
        + b"\0"
        + instructions.encode("utf-8")
        + b"\0"
        + static_material.encode("utf-8")
    )
    digest = hashlib.sha256(cache_identity).hexdigest()
    return f"manuscript:{digest[:40]}"


def _response_limits(model_name: str) -> Tuple[int, int]:
    """Return (max output tokens per request, max automatic follow-ups)."""
    if model_name in ASTRA_MODEL_IDS:
        return ASTRA_MAX_OUTPUT_TOKENS, ASTRA_MAX_AUTO_FOLLOWUPS
    return DEFAULT_MAX_OUTPUT_TOKENS, DEFAULT_MAX_AUTO_FOLLOWUPS


def _candidate_models() -> List[str]:
    """Return primary model plus unique fallbacks in order."""
    ordered = [MODEL, *MODEL_FALLBACKS]
    unique: List[str] = []
    for model_name in ordered:
        if model_name and model_name not in unique:
            unique.append(model_name)
    return unique


def _models_for_initial_request() -> List[str]:
    """Try the active model first, then any remaining candidates."""
    candidates = _candidate_models()
    if ACTIVE_MODEL and ACTIVE_MODEL in candidates:
        return [ACTIVE_MODEL, *[name for name in candidates if name != ACTIVE_MODEL]]
    return candidates


def _select_startup_model() -> None:
    """Resolve the requested model or a fallback before entering the prompt loop.

    models.retrieve() performs an access check without generating tokens. The real
    request still retains its normal fallback logic in case availability changes
    after startup or the model rejects the actual Responses API request.
    """
    global ACTIVE_MODEL

    last_not_found: Optional[Exception] = None
    for model_name in _candidate_models():
        try:
            client.models.retrieve(model_name)
            ACTIVE_MODEL = model_name
            return
        except NotFoundError as error:
            last_not_found = error
            if model_name == MODEL:
                print(
                    f"[WARNING] OpenAI API returned NotFound for requested model "
                    f"'{MODEL}'. The model ID may not exist or the API key may "
                    f"lack access.",
                    flush=True,
                )
                if MODEL in PREVIEW_ASTRA_MODELS:
                    print(
                        "[NOTICE] This Astra version is a future-model placeholder, "
                        "not a documented API model ID. "
                        "Documented Astra API models include 'gpt-6-astra', "
                        "'gpt-6.2-astra' and 'gpt-6.3-astra'.",
                        flush=True,
                    )

    raise RuntimeError(
        "No configured model is accessible during startup model check. "
        f"Tried: {', '.join(_candidate_models())}. "
        f"Last error: {last_not_found}"
    )


def _model_selection_status() -> str:
    """Return a concise human-readable summary of requested vs active model."""
    if not ACTIVE_MODEL:
        return "Model selection: NOT VERIFIED"
    if ACTIVE_MODEL == MODEL:
        return f"Model selection: OK - using requested model '{ACTIVE_MODEL}'."
    return (
        f"Model selection: FALLBACK - requested model '{MODEL}' is unavailable; "
        f"using '{ACTIVE_MODEL}'."
    )


def _supports_explicit_cache(model_name: str) -> bool:
    """Explicit breakpoints and prompt_cache_options are supported by GPT-5.6+ models."""
    return model_name.startswith(("gpt-5.6", "gpt-6"))


def _supports_legacy_extended_cache(model_name: str) -> bool:
    """Return whether a fallback supports prompt_cache_retention='24h'."""
    return model_name.startswith(LEGACY_EXTENDED_CACHE_PREFIXES)


def _cache_request_options(model_name: str, cache_key: str) -> Dict[str, Any]:
    """Return model-compatible request-wide prompt-cache parameters."""
    if _supports_explicit_cache(model_name):
        return {
            "prompt_cache_key": cache_key,
            "prompt_cache_options": {
                "mode": "explicit",
                "ttl": PROMPT_CACHE_TTL,
            },
        }

    if _supports_legacy_extended_cache(model_name):
        return {
            "prompt_cache_key": cache_key,
            "prompt_cache_retention": "24h",
        }

    # Very old fallback models may reject all explicit cache parameters.
    return {}


def _initial_input_payload(
    model_name: str,
    static_material: str,
    question: str,
) -> List[Dict[str, Any]]:
    """Create a stable cached prefix followed by the variable analysis task."""
    task_text = f"\n\n=== ANALYYSITEHTÄVÄ ===\n{question}"

    static_block: Dict[str, Any] = {
        "type": "input_text",
        "text": static_material,
    }

    if _supports_explicit_cache(model_name):
        static_block["prompt_cache_breakpoint"] = {"mode": "explicit"}

    return [
        {
            "role": "user",
            "content": [
                static_block,
                {
                    "type": "input_text",
                    "text": task_text,
                },
            ],
        }
    ]


def _safe_get_usage_value(response, attribute: str) -> Optional[int]:
    usage = getattr(response, "usage", None)
    if not usage:
        return None
    return getattr(usage, attribute, None)


def _safe_get_input_detail(response, attribute: str) -> Optional[int]:
    usage = getattr(response, "usage", None)
    details = getattr(usage, "input_tokens_details", None) if usage else None
    if not details:
        return None
    return getattr(details, attribute, None)


def _safe_get_output_detail(response, attribute: str) -> Optional[int]:
    usage = getattr(response, "usage", None)
    details = getattr(usage, "output_tokens_details", None) if usage else None
    if not details:
        return None
    return getattr(details, attribute, None)


def _incomplete_reason(response) -> Optional[str]:
    details = getattr(response, "incomplete_details", None)
    return getattr(details, "reason", None) if details else None


def _debug_response(label: str, response, cache_key: str) -> None:
    """Print token and cache diagnostics without dumping the response object."""
    text = response.output_text or ""
    input_tokens = _safe_get_usage_value(response, "input_tokens")
    cached_tokens = _safe_get_input_detail(response, "cached_tokens")
    cache_write_tokens = _safe_get_input_detail(response, "cache_write_tokens")
    output_tokens = _safe_get_usage_value(response, "output_tokens")
    reasoning_tokens = _safe_get_output_detail(response, "reasoning_tokens")
    total_tokens = _safe_get_usage_value(response, "total_tokens")

    cache_read_ratio: Optional[float] = None
    if input_tokens and cached_tokens is not None:
        cache_read_ratio = cached_tokens / input_tokens * 100.0

    ratio_text = f"{cache_read_ratio:.1f}%" if cache_read_ratio is not None else "n/a"

    print(
        f"[DEBUG] {label}: "
        f"model={getattr(response, 'model', ACTIVE_MODEL)}, "
        f"status={getattr(response, 'status', None)}, "
        f"incomplete_reason={_incomplete_reason(response)}, "
        f"input_tokens={input_tokens}, "
        f"cached_tokens={cached_tokens}, "
        f"cache_write_tokens={cache_write_tokens}, "
        f"cache_read_ratio={ratio_text}, "
        f"output_tokens={output_tokens}, "
        f"reasoning_tokens={reasoning_tokens}, "
        f"total_tokens={total_tokens}, "
        f"visible_chars={len(text)}, "
        f"cache_key={cache_key}",
        flush=True,
    )


def _create_initial_response(
    static_material: str,
    question: str,
    cache_key: str,
):
    """Create a new independent analysis, lazily falling back by model access."""
    global ACTIVE_MODEL

    last_not_found: Optional[Exception] = None
    models_to_try = _models_for_initial_request()
    first_model_to_try = models_to_try[0]

    if ACTIVE_MODEL and ACTIVE_MODEL != MODEL and first_model_to_try == ACTIVE_MODEL:
        print(
            f"[NOTICE] Requested model '{MODEL}' was unavailable earlier; "
            f"using fallback '{ACTIVE_MODEL}'.",
            flush=True,
        )

    for model_name in models_to_try:
        max_output_tokens, max_auto_followups = _response_limits(model_name)
        print(
            f"[DEBUG] Trying model for real request: '{model_name}' "
            f"(max_output_tokens={max_output_tokens}, "
            f"max_auto_followups={max_auto_followups})...",
            flush=True,
        )

        request_args: Dict[str, Any] = {
            "model": model_name,
            "instructions": EDITOR_INSTRUCTIONS,
            "input": _initial_input_payload(model_name, static_material, question),
            "max_output_tokens": max_output_tokens,
            "store": True,
        }
        request_args.update(_cache_request_options(model_name, cache_key))

        try:
            response = client.responses.create(**request_args)
            ACTIVE_MODEL = model_name
            if model_name != MODEL:
                print(
                    f"[WARNING] Requested model '{MODEL}' is unavailable. "
                    f"Falling back to '{model_name}'.",
                    flush=True,
                )
            print(f"[DEBUG] Active model: '{ACTIVE_MODEL}'", flush=True)
            return response
        except NotFoundError as error:
            last_not_found = error
            print(f"[DEBUG] Model '{model_name}' unavailable: {error}", flush=True)

    raise RuntimeError(
        "No configured model is accessible. "
        f"Tried: {', '.join(_candidate_models())}. "
        f"Last error: {last_not_found}"
    )


def _create_followup_response(
    previous_response_id: str,
    content: str,
    cache_key: str,
):
    """Continue an existing response chain with the already selected model."""
    if not ACTIVE_MODEL:
        raise RuntimeError("No active model exists for a follow-up request.")

    max_output_tokens, _ = _response_limits(ACTIVE_MODEL)
    request_args: Dict[str, Any] = {
        "model": ACTIVE_MODEL,
        "previous_response_id": previous_response_id,
        # Instructions are not inherited automatically with previous_response_id.
        "instructions": EDITOR_INSTRUCTIONS,
        "input": [
            {
                "role": "user",
                "content": content,
            }
        ],
        "max_output_tokens": max_output_tokens,
        "store": True,
    }
    request_args.update(_cache_request_options(ACTIVE_MODEL, cache_key))
    return client.responses.create(**request_args)


def _call_initial(static_material: str, question: str, cache_key: str):
    print(
        "[DEBUG] Sending NEW ANALYSIS request "
        "(stable manuscript prefix + variable task)...",
        flush=True,
    )
    response = _create_initial_response(static_material, question, cache_key)
    _debug_response("NEW ANALYSIS", response, cache_key)
    return response


def _call_followup(
    previous_response_id: str,
    content: str,
    index: int,
    cache_key: str,
):
    print(f"[DEBUG] Sending FOLLOWUP #{index}...", flush=True)
    response = _create_followup_response(previous_response_id, content, cache_key)
    _debug_response(f"FOLLOWUP #{index}", response, cache_key)
    return response


def _should_continue(response, followups_used_now: int) -> bool:
    """Continue only when output budget exhaustion is explicit or very likely."""
    max_output_tokens, max_auto_followups = _response_limits(ACTIVE_MODEL or MODEL)
    if followups_used_now >= max_auto_followups:
        return False

    status = getattr(response, "status", None)
    incomplete_reason = _incomplete_reason(response)

    if status == "incomplete":
        return incomplete_reason in (None, "max_output_tokens")

    if incomplete_reason is not None:
        return incomplete_reason == "max_output_tokens"

    output_tokens = _safe_get_usage_value(response, "output_tokens")
    visible_text = response.output_text or ""
    threshold = max_output_tokens - CONTINUE_THRESHOLD_TOKENS

    return (
        bool(visible_text.strip())
        and output_tokens is not None
        and output_tokens >= threshold
    )


def _make_followup_prompt(accumulated: List[str]) -> str:
    """Create a short continuation instruction with a visible seam marker."""
    visible_parts = [part for part in accumulated if part and part.strip()]
    current_output = "\n".join(visible_parts)

    if not current_output:
        return (
            "Jatka alkuperäisen tehtävän suorittamista edellisen vastauksen kontekstista. "
            "Aloita nyt varsinainen näkyvä vastaus. Älä kommentoi tokenrajaa, päättelyä, "
            "jatkokutsua tai näkyvän tekstin puuttumista. Noudata alkuperäistä formaattia."
        )

    tail = current_output[-FOLLOWUP_TAIL_CHARS:]
    return (
        "Jatka edellistä vastaustasi suoraan siitä kohdasta, johon se jäi.\n"
        "Älä kommentoi jatkamista, tokenrajaa tai teknistä kontekstia.\n"
        "Älä aloita alusta äläkä toista jo annettua tekstiä tai otsikoita.\n"
        "Jos viimeinen lause jäi kesken, jatka sitä suoraan.\n"
        "Säilytä täsmälleen sama vastausformaatti.\n\n"
        "Tulostetun vastauksen loppu saumakohdan tunnistamista varten:\n"
        "---\n"
        f"{tail}\n"
        "---"
    )


def ask_question(
    static_material: str,
    question: str,
    cache_key: str,
    previous_response_id: Optional[str] = None,
) -> Tuple[str, str]:
    """Run a new analysis or a deliberate follow-up, then auto-continue if cut."""
    accumulated: List[str] = []
    followups_used = 0

    if previous_response_id is None:
        response = _call_initial(static_material, question, cache_key)
    else:
        response = _call_followup(
            previous_response_id,
            question,
            index=0,
            cache_key=cache_key,
        )

    text = response.output_text or ""
    if text:
        accumulated.append(text)

    last_response_id = response.id

    while _should_continue(response, followups_used):
        followups_used += 1
        followup_prompt = _make_followup_prompt(accumulated)
        response = _call_followup(
            last_response_id,
            followup_prompt,
            index=followups_used,
            cache_key=cache_key,
        )

        text = response.output_text or ""
        if text:
            accumulated.append(text)
        last_response_id = response.id

    full_answer = "\n".join(accumulated)
    if not full_answer.strip():
        raise RuntimeError(
            "Model returned no visible response after automatic continuations. "
            f"Last status={getattr(response, 'status', None)!r}, "
            f"incomplete_reason={_incomplete_reason(response)!r}, "
            f"followups_used={followups_used}."
        )

    _, max_auto_followups = _response_limits(ACTIVE_MODEL or MODEL)
    if followups_used >= max_auto_followups and (
        _incomplete_reason(response) == "max_output_tokens"
        or (
            getattr(response, "status", None) == "incomplete"
            and _incomplete_reason(response) is None
        )
    ):
        print(
            "[WARNING] Automatic continuation limit reached before the response "
            "was completed. Use /jatka to continue manually if needed.",
            flush=True,
        )
    print(
        f"[DEBUG] Done. followups_used={followups_used}/{max_auto_followups}.",
        flush=True,
    )
    return full_answer, last_response_id


def _choose_model(configured_model: str) -> str:
    """Prompt for an optional model; Enter retains the configured default."""
    options = list(dict.fromkeys((configured_model, *SELECTABLE_MODELS)))
    print("Valitse malli (Enter säilyttää nykyisen valinnan):")
    for number, name in enumerate(options, start=1):
        current = " (nykyinen)" if name == configured_model else ""
        preview = " (ei julkaistu API:ssa)" if name in PREVIEW_ASTRA_MODELS else ""
        print(f"  {number}. {name}{current}{preview}")

    while True:
        try:
            answer = input("Mallin numero> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nMallin valinta keskeytettiin.", file=sys.stderr)
            sys.exit(2)

        if not answer:
            return configured_model
        if answer.isdecimal() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        print(f"Virhe: valitse numero 1–{len(options)} tai paina Enter.")


def _usage_exit(exit_code: int = 1) -> None:
    print("Usage: python3 editoi.py [--model=MODEL | --select-model] FILE1 [FILE2 ... FILE10]")
    print("       python3 editoi.py [--model MODEL] FILE1 [FILE2 ... FILE10]")
    print("Examples:")
    print("  python3 editoi.py manuscript.docx")
    print("  python3 editoi.py --select-model manuscript.docx")
    print("  python3 editoi.py --model=gpt-6.1-astra manuscript.docx")
    print("  python3 editoi.py --model=gpt-6.2-astra manuscript.docx")
    print("  python3 editoi.py --model=gpt-6.3-astra manuscript.docx")
    print("  python3 editoi.py --model gpt-5.6-terra mts.txt staccato.json")
    print(f"Default model: {DEFAULT_MODEL}")
    print(f"Picker models: {', '.join(SELECTABLE_MODELS)}")
    print("GPT-6.1 Astra is a speculative placeholder, not a published API ID.")
    print("OPENAI_MODEL can also set the model; --model takes precedence.")
    sys.exit(exit_code)


def _parse_cli_args(args: List[str]) -> Tuple[str, List[str]]:
    """Parse model options while leaving positional arguments as file paths."""
    requested_model = os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
    paths: List[str] = []
    choose_model = False
    index = 0

    while index < len(args):
        arg = args[index]

        if arg in ("-h", "--help"):
            _usage_exit(0)

        if arg == "--select-model":
            choose_model = True
        elif arg == "--model":
            index += 1
            if index >= len(args) or not args[index].strip():
                print("Error: --model requires a model name.", file=sys.stderr)
                _usage_exit(2)
            requested_model = args[index].strip()
        elif arg.startswith("--model="):
            requested_model = arg.split("=", 1)[1].strip()
            if not requested_model:
                print("Error: --model= requires a model name.", file=sys.stderr)
                _usage_exit(2)
        elif arg.startswith("--"):
            print(f"Error: Unknown option: {arg}", file=sys.stderr)
            _usage_exit(2)
        else:
            paths.append(arg)

        index += 1

    if not paths:
        _usage_exit()

    if choose_model:
        requested_model = _choose_model(requested_model)

    return requested_model, paths


def _print_command_help() -> None:
    print("Commands:")
    print("  <prompt>          Run a new independent analysis using the cached manuscript.")
    print("  /uusi <prompt>    Same as the default: start a new independent analysis.")
    print("  /jatka <prompt>   Continue the most recent response chain.")
    print("  /status           Show model and local prompt-cache key.")
    print("  /help             Show these commands.")
    print("  Ctrl-C            Exit.\n")


def main() -> None:
    global MODEL

    MODEL, paths = _parse_cli_args(sys.argv[1:])

    if len(paths) > MAX_INPUT_FILES:
        print(f"Error: Too many files. Max is {MAX_INPUT_FILES}, got {len(paths)}.")
        sys.exit(1)

    for path in paths:
        if not os.path.exists(path):
            print(f"Error: File not found: {path}")
            sys.exit(1)

    print(
        f"Dependencies OK: openai {OPENAI_SDK_VERSION}, "
        f"python-docx {PYTHON_DOCX_VERSION}."
    )
    print(f"Requested model: {MODEL}")
    try:
        _select_startup_model()
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
    print(_model_selection_status())
    max_output_tokens, max_auto_followups = _response_limits(ACTIVE_MODEL or MODEL)
    print(
        f"Response limits: {max_output_tokens} output tokens per request, "
        f"{max_auto_followups} automatic follow-ups."
    )
    print("Loading input files:")
    for path in paths:
        print(f"  - {path}")

    try:
        book_text = build_multi_file_payload(paths)
    except InputFileFormatError as error:
        print(f"Error loading files:\n{error}", file=sys.stderr)
        sys.exit(1)
    except Exception as error:
        print(
            f"Error loading files: {error.__class__.__name__}: {error}",
            file=sys.stderr,
        )
        sys.exit(1)

    static_material = build_static_material(book_text)
    cache_key = make_prompt_cache_key(EDITOR_INSTRUCTIONS, static_material)

    print("All files loaded.")
    print(f"Combined manuscript payload length: {len(book_text)} characters.")
    print(f"Stable cache prefix length: {len(static_material)} characters.")
    print(f"Local prompt_cache_key: {cache_key}")
    cache_model = ACTIVE_MODEL or MODEL
    print(
        f"{cache_model} uses the configured prompt-cache path when supported "
        f"(explicit-cache minimum TTL {PROMPT_CACHE_TTL})."
    )
    print(
        "Each ordinary prompt starts a fresh analysis, so previous analyses do not "
        "inflate or influence the next one. Use /jatka only for a real follow-up.\n"
    )
    _print_command_help()

    last_response_id: Optional[str] = None

    try:
        while True:
            raw_question = clean_text(input("Kysymys> ").strip())
            if not raw_question:
                continue

            if raw_question == "/help":
                _print_command_help()
                continue

            if raw_question == "/status":
                print(f"Requested model: {MODEL}")
                active_text = ACTIVE_MODEL or "(selected on first real request)"
                if ACTIVE_MODEL and ACTIVE_MODEL != MODEL:
                    active_text += " (fallback)"
                print(f"Active model: {active_text}")
                max_output_tokens, max_auto_followups = _response_limits(ACTIVE_MODEL or MODEL)
                print(
                    f"Response limits: {max_output_tokens} output tokens per request, "
                    f"{max_auto_followups} automatic follow-ups."
                )
                print(f"OpenAI SDK: {OPENAI_SDK_VERSION}")
                print(f"python-docx: {PYTHON_DOCX_VERSION}")
                print(f"Prompt cache key: {cache_key}")
                print(f"Explicit cache TTL: {PROMPT_CACHE_TTL}\n")
                continue

            continue_prefix = "/jatka "
            new_prefix = "/uusi "

            if raw_question.startswith(continue_prefix):
                question = raw_question[len(continue_prefix):].strip()
                if not question:
                    print("Anna /jatka-komennon jälkeen varsinainen kysymys.\n")
                    continue
                if not last_response_id:
                    print("Jatkettavaa vastausta ei vielä ole. Aja ensin tavallinen analyysi.\n")
                    continue

                print("\n[SENDING FOLLOW-UP TO THE MOST RECENT RESPONSE]\n")
                answer, last_response_id = ask_question(
                    static_material,
                    question,
                    cache_key,
                    previous_response_id=last_response_id,
                )
            else:
                question = raw_question
                if raw_question.startswith(new_prefix):
                    question = raw_question[len(new_prefix):].strip()
                    if not question:
                        print("Anna /uusi-komennon jälkeen varsinainen analyysiprompti.\n")
                        continue

                print("\n[SENDING NEW INDEPENDENT ANALYSIS WITH CACHED PREFIX]\n")
                answer, last_response_id = ask_question(
                    static_material,
                    question,
                    cache_key,
                    previous_response_id=None,
                )

            print("--- RESPONSE ---\n")
            print(answer)
            print("\n" + "-" * 80 + "\n")

    except KeyboardInterrupt:
        print("\n\nCtrl-C received. Exiting. Bye!")


if __name__ == "__main__":
    main()
