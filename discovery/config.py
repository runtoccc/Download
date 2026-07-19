from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

NCBI_EUTILS_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PUBMED_ARTICLE_BASE_URL = "https://pubmed.ncbi.nlm.nih.gov"
EUROPE_PMC_BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"
EUROPE_PMC_ARTICLE_BASE_URL = "https://europepmc.org/article"
OPENALEX_BASE_URL = "https://api.openalex.org"
OPENALEX_ARTICLE_BASE_URL = "https://openalex.org"
PUBMED_SOURCE_NAME = "pubmed"
EUROPE_PMC_SOURCE_NAME = "europepmc"
OPENALEX_SOURCE_NAME = "openalex"
DEFAULT_SOURCE_NAMES = [PUBMED_SOURCE_NAME, EUROPE_PMC_SOURCE_NAME, OPENALEX_SOURCE_NAME]

DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_DISCOVERY_ROOT_DIR = ROOT / "discovery_output"
DEFAULT_BY_SPECIES_DIR = DEFAULT_DISCOVERY_ROOT_DIR / "by_species"
DEFAULT_CACHE_DIR = DEFAULT_DISCOVERY_ROOT_DIR / "cache"
DEFAULT_WARNING_LOG_PATH = DEFAULT_DISCOVERY_ROOT_DIR / "discovery_warnings.log"
GLOBAL_METADATA_CANDIDATES_JSONL_PATH = DEFAULT_DISCOVERY_ROOT_DIR / "discovery_metadata_candidates.jsonl"
GLOBAL_METADATA_CANDIDATES_CSV_PATH = DEFAULT_DISCOVERY_ROOT_DIR / "discovery_metadata_candidates.csv"
GLOBAL_DISCOVERY_SUMMARY_PATH = DEFAULT_DISCOVERY_ROOT_DIR / "discovery_summary.json"

DEFAULT_TIMEOUT_SECONDS = 30
DEFAULT_MAX_RETRIES = 5
DEFAULT_BACKOFF_SECONDS = 1.0
DEFAULT_RATE_LIMIT_SECONDS_WITHOUT_API_KEY = 0.5
DEFAULT_RATE_LIMIT_SECONDS_WITH_API_KEY = 0.25
DEFAULT_RATE_LIMIT_SECONDS_GENERIC = 0.2
DEFAULT_RATE_LIMIT_SECONDS_EUROPEPMC = DEFAULT_RATE_LIMIT_SECONDS_GENERIC
DEFAULT_RATE_LIMIT_SECONDS_OPENALEX = 1.0
DEFAULT_MAX_ELAPSED_SECONDS_OPENALEX = 180

DEFAULT_ESEARCH_RETMAX = 500
DEFAULT_EFETCH_BATCH_SIZE = 200
DEFAULT_EUROPE_PMC_PAGE_SIZE = 1000
DEFAULT_OPENALEX_PAGE_SIZE = 200

HTTP_USER_AGENT = "fish-literature-discovery/2.0"

SEARCH_TERMS_FILENAME = "search_terms.json"
PUBMED_RAW_FILENAME = "pubmed_raw.jsonl"
EUROPEPMC_RAW_FILENAME = "europepmc_raw.jsonl"
OPENALEX_RAW_FILENAME = "openalex_raw.jsonl"
METADATA_CANDIDATES_JSONL_FILENAME = "metadata_candidates.jsonl"
METADATA_CANDIDATES_CSV_FILENAME = "metadata_candidates.csv"
SUMMARY_FILENAME = "summary.json"

GENERATED_ALIASES_FILENAME = "species_aliases.generated.json"
GENERATED_ALIASES_PATH = ROOT / GENERATED_ALIASES_FILENAME
DEFAULT_ALIAS_PATHS = [
    ROOT / GENERATED_ALIASES_FILENAME,
    ROOT / "species_aliases.json",
    DEFAULT_DATA_DIR / "species_aliases.json",
]

DEESEEK_CONFIG_LOCAL_FILENAME = "deepseek_config.local.json"
DEESEEK_CONFIG_EXAMPLE_FILENAME = "deepseek_config.example.json"

METADATA_FIELDS = [
    "species",
    "query_term",
    "query_term_details",
    "source",
    "source_record_id",
    "pmid",
    "pmcid",
    "doi",
    "title",
    "abstract",
    "journal",
    "year",
    "authors",
    "url",
    "retrieved_at",
    "openalex_match_strength",
]

BLOCKED_ALIAS_TERMS = {
    "fish",
    "catfish",
    "carp",
    "salmon",
    "trout",
    "cod",
    "grouper",
    "bullhead",
    "cichlid",
    "cyprinidae",
    "salmonidae",
    "ictaluridae",
    "ameiurus",
    "ictalurus",
}

AMBIGUOUS_ALIAS_TERMS = {
    "alaska cod",
    "black bass",
    "black cod",
    "butterfish",
    "medaka",
    "ricefish",
    "sea bass",
    "yellowtail amberjack",
}

MARKET_NAME_TOKENS = {
    "amberjack",
    "bass",
    "bream",
    "carp",
    "cod",
    "goby",
    "grouper",
    "lamprey",
    "medaka",
    "minnow",
    "molly",
    "perch",
    "ricefish",
    "salmon",
    "seabass",
    "seabream",
    "trout",
}

EXACT_TERM_TYPES = {
    "accepted_scientific_name",
    "synonym",
    "historical_name",
}

LEGACY_BY_SPECIES_FILENAMES = [
    "alias_bundle.json",
    "query_groups.json",
    "raw_pubmed_records.jsonl",
    "dedup_manifest.csv",
    "low_confidence_candidates.csv",
]

LEGACY_GLOBAL_PATHS = [
    DEFAULT_DATA_DIR / "discovery_manifest.csv",
    DEFAULT_DATA_DIR / "discovery_query_groups.json",
    DEFAULT_DATA_DIR / "low_confidence_candidates.csv",
    DEFAULT_DATA_DIR / "discovery_summary.json",
    DEFAULT_DATA_DIR / "discovery_metadata_candidates.jsonl",
    DEFAULT_DATA_DIR / "discovery_metadata_candidates.csv",
]

OPENALEX_EXCLUDED_TITLE_PATTERNS = [
    "specimen collection data",
    "field guide",
    "bibliography",
    "catalogue",
    "annual status report",
    "congress",
    "proceedings volume",
]
