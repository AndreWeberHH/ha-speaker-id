"""Constants."""

DOMAIN = "voice_speaker_id"

CONF_API_KEY = "api_key"
CONF_SOURCE = "source_entity"
DEFAULT_SOURCE = "stt.home_assistant_cloud"

STATE_UNCERTAIN = "unsicher"
STATE_UNRECOGNIZED = "unbekannt"
RESERVED_NAMES = {STATE_UNCERTAIN, STATE_UNRECOGNIZED, "unknown", "unavailable"}

# The transcript never waits longer than this for the comparison
HOLD_SECONDS = 0.4
REQUEST_SECONDS = 4
MAX_AUDIO_SECONDS = 30

# A question may use the voice of its own request for this long
RESULT_SECONDS = 120
# How long a question waits for a comparison that still runs
RESULT_WAIT_SECONDS = 1

PERSONS_REFRESH_SECONDS = 60

ENROLL_SAMPLES = 15
ENROLL_IDLE_SECONDS = 180
