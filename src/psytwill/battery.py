"""The clamped feature battery — psytwill-space v0.1's input declaration.

psytwill-space is fit over a *battery* of extractor spaces (viz2psy, aud2psy,
word2psy). Fitting weights against a battery that keeps changing underneath
would make "the space" uncitable, so the battery is **clamped**: every model
is pinned to the exact checkpoint (§4.1's identity for learned weights), its
feature inventory, and the extractor version it was clamped against. After
the clamp, a model enters or changes only through the admission test
(``psytwill compare`` complementarity) and a battery version bump.

Sequencing decision of record (mmmdata-agents
``docs/workbench/psytwill-space/log.md``, 2026-08-25): additions first
(extractors A-G), then the two-sided declared-vs-emitted audit, then this
clamp, then the block basis and the external-corpus fits. This module is the
clamp. It is a *declaration*, deliberately dependency-free: the extractor
packages are not psytwill dependencies, so the registry cross-check
(:func:`check_registry`) takes the registry's names as an argument and the
contract tests skip it when an extractor is not importable.

Two checks, both directional (a declaration-based gate is a filter with two
sides — the stimfeat-campaign lesson):

- :func:`check_sidecar` — does an emitted sidecar (a §4.1 ``<stem>.meta.json``
  or a psytwill group ``*_features.meta.json``) name only battery models, at
  the pinned checkpoints and prefixes, and at or above a model's version floor
  (``min_version``, battery 0.7) where one is declared? Runs over an mmmdata store *and* over
  fit-corpus features: external extraction that drifts from the pin is
  refused before it can found a block.
- :func:`check_registry` — does a live extractor registry match the battery
  in both directions (nothing in the battery the package no longer ships,
  nothing shipped that the battery has not admitted or explicitly excluded)?

**Backbones and probe heads** (battery 0.6). A *backbone* (:data:`BACKBONES`,
e.g. ``vitl14``) is a frozen network's raw embedding, stored once so that the
*heads* reading it (``BatteryModel.backbone``) are applied on CPU from the
stored table (``viz2psy head``) rather than re-running the network per head
(psytwill-space 0.3.0 rule 6.12: a probe costs a CPU fit, not a GPU pass). A
backbone is pinned like a member, so its sidecars pass :func:`check_sidecar`,
but it is no feature space: never a block member, never attached, never in a
group table.

**Candidates** (battery 0.8). A *candidate* (:data:`CANDIDATES`) is a model
proposed for a block and not yet admitted. It is pinned like a member, so what
its screen scored is checkable, but it is in no block, no default group table
and no ``"*"`` cell of a pass manifest: the fit-corpus driver runs it only
where a pass cell names it (psytwill-space 0.3.0 rule 6.11). Admission moves
the entry to :data:`BATTERY` with a version bump; a declined candidate moves to
:data:`NOT_ADMITTED` with its reason.

**Attached models** (battery 0.4). A model with ``attached=True`` is pinned like
any other, so its tables may sit in group tables and pass :func:`check_sidecar`.
It is never a block member: ``space fit`` leaves it out of a block's default
members and refuses it in ``--members`` (it may still be an outside target).
It ships through a release's ``attached`` section.

``dim`` is the model's native feature count — per row of the table it writes
(word-level for word2psy scalar profiles; chunk aggregates multiply that by
the four ``_mean/_sd/_min/_max`` suffixes, a consumer-side fact).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Iterable, Mapping

from psytwill.exceptions import BatteryError

#: 0.2 (2026-10-15): places 416 -> 467 columns, re-clamped against viz2psy
#: 0.13.0, whose Places365 label fix changed the inventory under an unchanged
#: checkpoint string. A fit founded on battery 0.1 saw 314 scene columns.
#: 0.3 (2026-11-09): caption_vlm admitted (viz2psy 0.18.0), a text-kind
#: producer like caption; no block basis changes (text never enters V).
#: 0.5 (2026-11-28): presence gates (`GATES`, `BatteryModel.gates`) for the
#: placement contract, audited against emitted presence (`speech` implies `sone`, not
#: `voiced`; egemaps has its own `egemaps_voiced`); no model, pin or inventory changes.
#: 0.6 (2026-12-02): backbones (`BACKBONES`: vitl14) and `BatteryModel.backbone` on the
#: probe heads that read one (rule 6.12); re-clamped against the releases current that
#: day. No member, pin or inventory changes.
#: 0.7 (2026-12-03): version floors (`BatteryModel.min_version`). `faces` >= viz2psy 0.21.0,
#: where YuNet moved to a 540 px short side at score >= 0.8 under the same checkpoint
#: string (psytwill-space 0.3.0 rule 3c.1, one detector per gate). Older faces sidecars
#: now fail `check_sidecar` (`version_below_floor`), so the fit-corpus driver re-runs them.
#: 0.8 (2026-12-08): candidates (`CANDIDATES`: moten, vjepa2, pose, oasis) and the gates of
#: pose's split members; re-clamped against viz2psy 0.25.0, the first release to ship
#: them. No member, pin or inventory changes.
#: 0.9 (2026-12-12): psytwill-space 0.3.0's class-6 dispositions (rule 6.11). `moten` and
#: `vjepa2` ADMITTED to D (brain gap gain over V + D on the motion-cortex register); `pose`
#: and `oasis` declined (no gap gain) and moved to NOT_ADMITTED. CANDIDATES is empty. Pins,
#: dims and version floors are unchanged, so no re-clamp.
BATTERY_VERSION = "0.9"  # 0.4: attached models (context_affect, experiential, lexical_norms_experiential)
BATTERY_CLAMPED_ON = "2026-12-08"

#: Extractor versions the battery was clamped against. Outputs already in
#: the mmmdata store span earlier versions of the same checkpoints (aud2psy
#: 0.13.1-0.17.0, viz2psy 0.7.0-0.9.0, word2psy 0.6.0-0.9.0); their
#: changelogs record no feature-output change across those ranges, and the
#: pin that matters is the checkpoint, not the package version — except
#: places, whose columns viz2psy 0.13.0 changed under the same checkpoint
#: (battery 0.2): viz2psy stores older than 0.13.0 hold the 314-column form.
#:
#: 2026-11-29: corrected to the versions released as of BATTERY_CLAMPED_ON
#: (2026-11-13, the battery 0.4 clamp). Battery 0.4 added the attached models
#: without updating this map, which still named the battery 0.3 versions,
#: older than the releases that first ship those models. Battery 0.5 changed
#: no model, pin or inventory, so the clamp date (and these versions) stand;
#: a release dated after the clamp (aud2psy 0.24.0) is deliberately not named.
#:
#: 2026-12-02 (battery 0.6): re-clamped on the day viz2psy 0.24.0 ships `viz2psy
#: head`; aud2psy 0.24.0 (2026-11-14) is the release current that day.
EXTRACTOR_VERSIONS: dict[str, str] = {
    "viz2psy": "0.25.0",  # 0.9.0 in battery 0.1, 0.13.0 in 0.2, 0.18.0 in 0.3, 0.23.0 in 0.4-0.5, 0.24.0 in 0.6-0.7
    "aud2psy": "0.24.0",  # 0.17.0 through battery 0.3, 0.23.0 in 0.4-0.5
    "word2psy": "0.14.0",  # 0.9.0 through battery 0.3
}

#: Prefix nestings Contract B §4.1 documents as intentional and resolvable by
#: the greedy longest-match rule: (child, parent).
NESTED_PREFIX_EXCEPTIONS: frozenset[tuple[str, str]] = frozenset(
    {
        ("clip_text", "clip"),
        ("clap_text", "clap"),
        ("ebind_text", "ebind"),
        ("ebind_audio", "ebind"),
        ("speech_emotion", "speech"),
        ("speech_rate", "speech"),
        ("caption_vlm", "caption"),
        ("lexical_norms_experiential", "lexical_norms"),
    }
)

KINDS = ("embedding", "profile", "text", "events")


@dataclass(frozen=True)
class Gate:
    """A presence gate: one detector and threshold that turns members on or off.

    ``implies`` names gates that are on wherever this one is (a declaration,
    not a measurement: ``space fit``'s row census counts the fit rows whose
    presence pattern breaks it). A gate class is a set of gates closed under
    ``implies`` (:func:`psytwill.placement.gate_classes`).
    """

    name: str
    detector: str
    implies: tuple[str, ...] = ()
    notes: str = ""


#: Gates by name (battery 0.5, 2026-11-28; psytwill-space 0.3.0 rule 5.4: gate
#: classes are declared from the members' gates, never from a dataset). Each
#: gate is the presence condition behind a producer's `undefined` null
#: declaration (Contract B 1.1), one per detector and threshold. The
#: implications follow the scoping effort's A chain (any audio -> loud ->
#: voiced -> speech); every other pair is left free, so the classes enumerate
#: it both ways.
GATES: dict[str, Gate] = {
    g.name: g
    for g in (
        Gate("not_silent", "the 10 s CLAP context window is at or above SILENCE_DBFS (-80 dBFS); "
                           "below it is digital silence (aud2psy music_emotion, sound_events)"),
        Gate("chroma", "some chroma frame in the window has smoothed chroma energy >= 1e-6 (aud2psy tonal)"),
        Gate("sone", "window mean Zwicker loudness >= SHARPNESS_MIN_SONE (0.25 sone) (aud2psy psychoacoustic)",
             implies=("not_silent", "chroma")),
        Gate("voiced", "some pYIN frame in the grid window is voiced (aud2psy pitch)", implies=("sone",)),
        Gate("speech", "the window's speech measure under the run's speech gate (diarized-turn coverage) "
                       "is >= GATE_MIN_SPEECH (0.25) (aud2psy egemaps, speech_emotion)",
             implies=("sone",),
             notes="not `voiced`: pYIN can find no voiced frame in a window that passes the speech "
                   "gate (emitted data, 2026-11-28)"),
        Gate("egemaps_voiced", "speech, and openSMILE finds a voiced frame in the window (aud2psy egemaps "
                               "is undefined where every frame is unvoiced)",
             implies=("speech",),
             notes="openSMILE's voicing test is its own detector, not pYIN's `voiced`"),
        Gate("words", "a transcribed word is active in the grid window (aud2psy speech_rate)",
             implies=("sone",)),
        Gate("turn", "a diarized speaker is active in the grid window (aud2psy conversation)",
             implies=("sone",)),
        Gate("motion_energy", "mean optical-flow magnitude > COHERENCE_MIN_ENERGY (viz2psy motion)"),
        Gate("two_faces", "YuNet (score >= 0.8, short side 540) finds at least two faces (viz2psy faces: "
                          "the centre distance needs one, the mutual distance two)"),
        Gate("person_facing", "RT-DETR (score >= 0.5, at least 10 % of the picture's height) finds a person whose "
                              "facing is defined: 3 visible upper-body keypoints, one on the head (viz2psy pose)"),
        Gate("pair_facing", "the two closest people both have a defined facing (viz2psy pose)",
             implies=("person_facing",)),
        Gate("two_words", "at least two words of the chunk have a value (a chunk aggregate's sd, ddof 1; "
                          "word2psy lexical_norms, wordform, gpt2_surprisal on chunk tables)",
             notes="a word-level table has no sd aggregate, so there these members are ungated"),
    )
}

#: Gates of the members a split model is fitted as (``psytwill.space.MEMBER_SPLITS``):
#: faces' count and areas are defined on every image, its two distances need two faces;
#: pose's count is defined on every frame, its other columns need one person or a pair.
SPLIT_MEMBER_GATES: dict[str, tuple[str, ...]] = {
    "faces_extent": (),
    "faces_layout": ("two_faces",),
    "pose_people": (),
    "pose_person": ("person_facing",),
    "pose_pair": ("pair_facing",),
}
MODALITIES = ("visual", "audio", "text")


@dataclass(frozen=True)
class BatteryModel:
    """One battery member, pinned."""

    model: str  # registry name == default column prefix
    extractor: str  # viz2psy | aud2psy | word2psy
    modality: str  # visual | audio | text
    kind: str  # embedding | profile | text | events
    dim: int | None  # native feature count; None for non-numeric tables
    checkpoint: str | None  # None == analytic, no learned weights
    extra_prefixes: tuple[str, ...] = ()
    #: the context window each row reads, when ONE window covers every column:
    #: seconds (a centred window, as every aud2psy window is), "grid" (each row
    #: reads only its own grid step) or None = NOT PINNED. None never means "no
    #: window": a member with no pin and no Contract B 1.4 window labels is
    #: undeclared, and `release write` refuses it in a time-keyed block. Models
    #: whose columns use different windows (rhythm, onsets, psychoacoustic,
    #: conversation, speech_rate) cannot be pinned here; their labels say.
    window_sec: float | str | None = None
    notes: str = field(default="")
    attached: bool = False  # pinned, allowed in group tables, never a block member
    #: the gates (names in :data:`GATES`) that must all be on for the model to
    #: be present in a row: its declared `undefined` nulls, named once by
    #: detector (psytwill-space 0.3.0 rule 5.4). () = ungated. A split member's
    #: own gates are in :data:`SPLIT_MEMBER_GATES`
    gates: tuple[str, ...] = ()
    #: the backbone (a name in :data:`BACKBONES`) this model is a head on: its
    #: columns are a function of that backbone's stored embedding alone, so it is
    #: applied on CPU from the stored table (`viz2psy head`). None = scored itself.
    backbone: str | None = None
    #: the oldest extractor version whose output this pin accepts. Set when a model's
    #: emitted semantics changed under an unchanged checkpoint string (a detector's
    #: threshold or input size), so the checkpoint check alone cannot tell the two
    #: apart: an older sidecar, or one that records no version, is a
    #: ``version_below_floor`` violation. None = any version the checkpoint matches.
    min_version: str | None = None

    @property
    def prefixes(self) -> tuple[str, ...]:
        return (self.model,) + self.extra_prefixes

    @property
    def learned(self) -> bool:
        return self.checkpoint is not None


def _m(*args: Any, **kwargs: Any) -> BatteryModel:
    return BatteryModel(*args, **kwargs)


_CLAP = "laion/larger_clap_music_and_speech"
_CLIP = "ViT-B-32/laion2b_s34b_b79k"
_EBIND = "encord-team/ebind-full"
_FASTTEXT = "crawl-300d-2M-subword"

BATTERY: dict[str, BatteryModel] = {
    m.model: m
    for m in (
        # ---- viz2psy 0.18.0 (16) ------------------------------------------
        _m("aesthetics", "viz2psy", "visual", "profile", 1,
           "ViT-L-14/openai+sac+logos+ava1-l14-linearMSE", backbone="vitl14",
           notes="an MLP head on vitl14 (viz2psy >= 0.24.0 applies it from the stored table)"),
        _m("caption", "viz2psy", "visual", "text", None,
           "Salesforce/blip-image-captioning-large",
           notes="caption_text (dtype string); the word2psy cap: source"),
        _m("caption_vlm", "viz2psy", "visual", "text", None,
           "Qwen/Qwen3-VL-8B-Instruct@0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
           notes="caption_vlm_text (dtype string), caption-prompt v1; video only, "
                 "the word2psy vlmcap_ source. Greedy bf16 captions differ across GPU "
                 "types: extract every cell on one (H100)"),
        _m("clip", "viz2psy", "visual", "embedding", 512, _CLIP),
        _m("context_affect", "viz2psy", "visual", "profile", 2, "ViT-L-14/openai+context_affect_v1",
           attached=True, backbone="vitl14", notes="attached: VEATIC valence / arousal probe on CLIP ViT-L-14 "
                                "(viz2psy >= 0.22.0)"),
        _m("depth", "viz2psy", "visual", "profile", 6,
           "depth-anything/Depth-Anything-V2-Small-hf",
           notes="relative depth, per-image normalized; stats only"),
        _m("dinov2", "viz2psy", "visual", "embedding", 768, "dinov2_vitb14",
           notes="sidecars before viz2psy 0.13.0 read the pattern as "
                 "dinov_{NNN}; columns are dinov2_###"),
        _m("ebind", "viz2psy", "visual", "embedding", 1024, _EBIND),
        _m("emonet", "viz2psy", "visual", "profile", 20,
           "emonet-pytorch/osf-amdju"),
        _m("experiential", "viz2psy", "visual", "profile", 59, "ViT-L-14/openai+experiential_v1",
           attached=True, backbone="vitl14", notes="attached: Binder experiential attributes, image probe on CLIP "
                                "ViT-L-14 (viz2psy >= 0.23.0)"),
        _m("faces", "viz2psy", "visual", "profile", 5,
           "opencv_zoo/face_detection_yunet_2023mar", gates=("two_faces",), min_version="0.21.0",
           notes="presence-gated (NaN without a face); real-photo domain. Floor 0.21.0: "
                 "earlier viz2psy ran YuNet at score >= 0.9 on the native size, "
                 "under the same checkpoint (battery 0.7)"),
        _m("gist", "viz2psy", "visual", "embedding", 512, None),
        _m("llstat", "viz2psy", "visual", "profile", 17, None),
        _m("motion", "viz2psy", "visual", "profile", 7, None, window_sec="grid", gates=("motion_energy",),
           notes="video only (frame pairs); absent from image sources"),
        _m("moten", "viz2psy", "visual", "profile", 83, None, window_sec=1.17, min_version="0.25.0",
           notes="D: position-pooled motion energy (pymoten's Gabor pyramid); video only. "
                 "Admitted battery 0.9 (psytwill-space 0.3.0, rule 6.11)"),
        _m("vjepa2", "viz2psy", "visual", "embedding", 1024, "facebook/vjepa2-vitl-fpc64-256@b3c1679b7c34",
           window_sec=2.0, min_version="0.25.0",
           notes="D: V-JEPA 2 ViT-L, mean over space-time tokens; video only. "
                 "Admitted battery 0.9 (psytwill-space 0.3.0, rule 6.11)"),
        _m("places", "viz2psy", "visual", "profile", 467,
           "wideresnet18_places365", extra_prefixes=("sunattr",),
           notes="365 scene + 102 sunattr columns; stores written before "
                 "viz2psy 0.13.0 carry 314 scene columns under the same "
                 "checkpoint (battery 0.1)"),
        _m("resmem", "viz2psy", "visual", "profile", 1, "resmem-pretrained"),
        _m("saliency", "viz2psy", "visual", "embedding", 576,
           "DeepGazeIIE-pretrained", notes="saliency_{XX}_{YY} 24x24 grid"),
        _m("yolo", "viz2psy", "visual", "profile", 85, "yolov8n.pt"),
        # ---- aud2psy 0.17.0 (20) ------------------------------------------
        _m("beats", "aud2psy", "audio", "events", 1, "beat_this/final0",
           notes="point events on `time`; pooled through --window"),
        _m("clap", "aud2psy", "audio", "embedding", 512, _CLAP,
           window_sec=10.0),
        _m("conversation", "aud2psy", "audio", "profile", 6, None, gates=("turn",),
           notes="derived from the diarize turn table; presence-gated"),
        _m("diarize", "aud2psy", "audio", "events", None,
           "pyannote/speaker-diarization-community-1",
           notes="turn table (speaker, onset, offset); a pooling schema and "
                 "conversation's input, not a feature space"),
        _m("ebind_audio", "aud2psy", "audio", "embedding", 1024, _EBIND,
           window_sec=2.0,
           notes="store cells extracted at 0.13.1 predate the window_sec "
                 "sidecar key; 2.0 s is the contract value"),
        _m("egemaps", "aud2psy", "audio", "profile", 25, None, window_sec="grid", gates=("egemaps_voiced",),
           notes="speech-gated"),
        _m("loudness", "aud2psy", "audio", "profile", 2, None, window_sec="grid"),
        _m("music_emotion", "aud2psy", "audio", "profile", 2, _CLAP,
           window_sec=10.0, gates=("not_silent",)),
        _m("onsets", "aud2psy", "audio", "profile", 3, None),
        _m("pitch", "aud2psy", "audio", "profile", 2, None, window_sec="grid", gates=("voiced",)),
        _m("psychoacoustic", "aud2psy", "audio", "profile", 4, None, gates=("sone",)),
        _m("rhythm", "aud2psy", "audio", "profile", 3, None),
        _m("sound_events", "aud2psy", "audio", "profile", 16, _CLAP,
           window_sec=10.0, gates=("not_silent",)),
        _m("spectral", "aud2psy", "audio", "profile", 5, None, window_sec="grid"),
        _m("speech", "aud2psy", "audio", "profile", 1, "silero_vad_v6.onnx", window_sec="grid"),
        _m("speech_emotion", "aud2psy", "audio", "profile", 3,
           "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",
           window_sec=4.0, gates=("speech",), notes="speech-gated"),
        _m("speech_rate", "aud2psy", "audio", "profile", 3, None, gates=("words",),
           notes="speech-gated; derived from transcribe word timings"),
        _m("timbre", "aud2psy", "audio", "profile", 21, None, window_sec="grid"),
        _m("tonal", "aud2psy", "audio", "profile", 3, None, window_sec=3.0, gates=("chroma",),
           notes="3 s chroma window on every column; aud2psy declares it from 0.22.0"),
        _m("transcribe", "aud2psy", "audio", "text", None, "large-v3",
           notes="Whisper transcript (+ words table); the word2psy "
                 "transcript: source"),
        # ---- word2psy 0.9.0 (13) ------------------------------------------
        _m("clap_text", "word2psy", "text", "embedding", 512, _CLAP,
           notes="backend package_version recorded as 'unknown' in sidecars"),
        _m("clip_text", "word2psy", "text", "embedding", 512, _CLIP),
        _m("ebind_text", "word2psy", "text", "embedding", 1024, _EBIND),
        _m("emotion", "word2psy", "text", "profile", 28,
           "SamLowe/roberta-base-go_emotions"),
        _m("fasttext", "word2psy", "text", "embedding", 300, _FASTTEXT),
        _m("gpt2_surprisal", "word2psy", "text", "profile", 1, "gpt2", gates=("two_words",),
           notes="word-level; chunk tables carry the four aggregates"),
        _m("interaction", "word2psy", "text", "profile", 7, None),
        _m("lexical_norms", "word2psy", "text", "profile", 24,
           f"{_FASTTEXT}+ridge", gates=("two_words",),
           notes="unclipped ridge extrapolations anchored to rating scales; "
                 "animacy CV r2 .719"),
        _m("lexical_norms_experiential", "word2psy", "text", "profile", 40, f"{_FASTTEXT}+experiential_v1",
           attached=True, notes="attached: Binder experiential attributes, word probe on fastText "
                                "(word2psy >= 0.14.0); chunk tables carry the four aggregates"),
        _m("minilm", "word2psy", "text", "embedding", 384,
           "sentence-transformers/all-MiniLM-L6-v2"),
        _m("readability", "word2psy", "text", "profile", 7, None),
        _m("sentiment", "word2psy", "text", "profile", 3,
           "cardiffnlp/twitter-roberta-base-sentiment-latest"),
        _m("word2vec", "word2psy", "text", "embedding", 300,
           "word2vec-google-news-300"),
        _m("wordform", "word2psy", "text", "profile", 4, None, gates=("two_words",)),
    )
}


#: Backbones (battery 0.6): a frozen network's raw embedding, stored once per
#: source unit so the heads on it (``BatteryModel.backbone``) run on CPU. Pinned
#: like members (so their sidecars pass :func:`check_sidecar`), never block
#: members, never attached, never aggregated into group tables.
BACKBONES: dict[str, BatteryModel] = {
    m.model: m
    for m in (
        _m("vitl14", "viz2psy", "visual", "embedding", 768, "ViT-L-14/openai",
           notes="L2-normalised CLIP ViT-L-14 (OpenAI) embedding of the squashed image, the "
                 "input aesthetics, context_affect and experiential read; an extraction "
                 "cache for their heads, not a feature space"),
    )
}


#: Candidates (battery 0.8): proposed for a block, not admitted. Pinned like
#: members (their sidecars pass :func:`check_sidecar`), in no block and no default
#: group table; extracted only where a pass cell names them. ``min_version`` is the
#: first release that ships them: an analytic model has no checkpoint to tell a
#: development build's output apart.
CANDIDATES: dict[str, BatteryModel] = {}  # battery 0.9: moten, vjepa2 admitted; pose, oasis declined


def heads_on(backbone: str, battery: Mapping[str, BatteryModel] | None = None) -> list[str]:
    """Battery models that are heads on ``backbone``, in battery order."""
    return [m.model for m in (BATTERY if battery is None else battery).values() if m.backbone == backbone]


#: Models an extractor ships that the battery deliberately does NOT admit,
#: each with its reason. :func:`check_registry` counts them as accounted for,
#: so declining a model is a recorded decision rather than a red test; a
#: model listed here and in the battery is refused by :func:`_validate`.
NOT_ADMITTED: dict[str, dict[str, str]] = {
    "viz2psy": {
        "vgg19": "generic CNN control arm for the functional-space stimulus route "
                 "(mmmdata-agents workbench functional-space, 2026-09-28). Not a "
                 "psytwill-space member: admission would add it to V at the next fit, "
                 "where dinov2/clip/places/gist already cover it (Ben 2026-10-01).",
        "pose": "candidate for D (people's position in depth, facing and closest pair; viz2psy "
                "0.25.0), declined at psytwill-space 0.3.0 (battery 0.9): its brain gap gain over "
                "V + D was under the decided floor, so the gap test failed (rule 6.11).",
        "oasis": "candidate for V (OASIS valence / arousal probe on CLIP ViT-L-14; viz2psy "
                 "0.25.0), declined at psytwill-space 0.3.0 (battery 0.9): valid on held-out "
                 "OASIS images, but no gap gain over V on the film affect register (rule 6.11).",
    },
    "aud2psy": {
        "phonetics": "candidate A member (articulatory features from a CTC phone "
                     "recognizer, aud2psy 0.23.0). Extracted for its admission "
                     "screen only; it joins the battery, with a bump, only if admitted.",
    },
}


_VERSION_RE = re.compile(r"\d+(?:\.\d+)*")


def version_key(value: Any) -> tuple[int, ...] | None:
    """The numeric release of a version string (``"0.21.0"``, ``"0.21.0.dev3"`` -> (0, 21, 0)),
    or None when ``value`` does not start with one."""
    m = _VERSION_RE.match(str(value).strip()) if value is not None else None
    return tuple(int(x) for x in m.group().split(".")) if m else None


def _vcmp(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    """Compare two version keys, padding the shorter with zeros (0.21 == 0.21.0)."""
    n = max(len(a), len(b))
    a, b = a + (0,) * (n - len(a)), b + (0,) * (n - len(b))
    return (a > b) - (a < b)


def _validate(battery: Mapping[str, BatteryModel],
              not_admitted: Mapping[str, Mapping[str, str]] = NOT_ADMITTED,
              backbones: Mapping[str, BatteryModel] = BACKBONES,
              candidates: Mapping[str, BatteryModel] = CANDIDATES) -> None:
    for c in candidates.values():
        if c.model in battery or c.model in backbones:
            raise BatteryError(f"{c.model} is both a candidate and a battery member or backbone; "
                               "admission moves the entry")
        if c.model in not_admitted.get(c.extractor, {}):
            raise BatteryError(f"{c.model} is both a candidate and NOT_ADMITTED; a declined candidate moves the entry")
        if c.attached:
            raise BatteryError(f"candidate {c.model}: attached is a disposition, not a candidate's state")
    members = [*battery.values(), *candidates.values()]
    for ext, models in not_admitted.items():
        if ext not in EXTRACTOR_VERSIONS:
            raise BatteryError(f"NOT_ADMITTED names unknown extractor {ext!r}")
        both = sorted(m for m in models if m in battery and battery[m].extractor == ext)
        if both:
            raise BatteryError(f"{ext} model(s) {both} are both admitted and NOT_ADMITTED")
        both = sorted(m for m in models if m in backbones)
        if both:
            raise BatteryError(f"{ext} model(s) {both} are both backbones and NOT_ADMITTED")
    for b in backbones.values():
        if b.model in battery:
            raise BatteryError(f"{b.model} is both a backbone and a battery member")
        if b.attached or b.gates or b.backbone or b.kind != "embedding" or b.checkpoint is None:
            raise BatteryError(f"backbone {b.model}: a backbone is an ungated learned embedding, "
                               "never attached, not itself a head")
    for m in members:
        if m.backbone is None:
            continue
        bb = backbones.get(m.backbone)
        if bb is None:
            raise BatteryError(f"{m.model}: backbone {m.backbone!r} is not in BACKBONES")
        if bb.extractor != m.extractor:
            raise BatteryError(f"{m.model}: a head runs in its backbone's extractor ({bb.extractor}), "
                               f"not {m.extractor}")
        if not (m.checkpoint or "").startswith(bb.checkpoint + "+"):
            raise BatteryError(f"{m.model}: checkpoint {m.checkpoint!r} does not name its backbone "
                               f"{bb.checkpoint!r} (`<backbone>+<head>`)")
    for m in [*members, *backbones.values()]:
        if m.min_version is None:
            continue
        floor = version_key(m.min_version)
        if floor is None:
            raise BatteryError(f"{m.model}: min_version {m.min_version!r} is not a version")
        if _vcmp(floor, version_key(EXTRACTOR_VERSIONS[m.extractor])) > 0:
            raise BatteryError(f"{m.model}: min_version {m.min_version} is above the clamp "
                               f"({m.extractor} {EXTRACTOR_VERSIONS[m.extractor]})")
    for g in GATES.values():
        bad = [h for h in g.implies if h not in GATES]
        if bad:
            raise BatteryError(f"gate {g.name!r} implies unknown gate(s) {bad}")
    _gate_order(GATES)  # refuses a cycle
    for name, gs in [(m.model, m.gates) for m in members] + list(SPLIT_MEMBER_GATES.items()):
        bad = [g for g in gs if g not in GATES]
        if bad:
            raise BatteryError(f"{name}: unknown gate(s) {bad}")
    owners: dict[str, str] = {}
    for m in [*members, *backbones.values()]:
        if m.extractor not in EXTRACTOR_VERSIONS:
            raise BatteryError(f"{m.model}: unknown extractor {m.extractor!r}")
        if m.modality not in MODALITIES or m.kind not in KINDS:
            raise BatteryError(f"{m.model}: bad modality/kind")
        for p in m.prefixes:
            if p in owners:
                raise BatteryError(f"prefix {p!r} owned by both {owners[p]} and {m.model}")
            owners[p] = m.model
    for child in owners:
        for parent in owners:
            if child != parent and child.startswith(parent + "_"):
                if (child, parent) not in NESTED_PREFIX_EXCEPTIONS:
                    raise BatteryError(
                        f"prefix {child!r} nests under {parent!r} outside the "
                        "§4.1 exception set"
                    )


def _gate_order(gates: Mapping[str, Gate]) -> list[str]:
    """Gates in an order where each comes after every gate it implies (refuses a cycle)."""
    out: list[str] = []
    state: dict[str, int] = {}

    def visit(n: str, path: tuple[str, ...]) -> None:
        if state.get(n) == 2:
            return
        if state.get(n) == 1:
            raise BatteryError(f"gate implications form a cycle: {' -> '.join(path + (n,))}")
        state[n] = 1
        for h in gates[n].implies:
            visit(h, path + (n,))
        state[n] = 2
        out.append(n)

    for n in gates:
        visit(n, ())
    return out


def model_gates(model: str) -> tuple[str, ...]:
    """The gates a block member needs on (a split member's own, else its model's; () if unknown)."""
    if model in SPLIT_MEMBER_GATES:
        return SPLIT_MEMBER_GATES[model]
    m = pinned_model(model)
    return () if m is None else m.gates


_validate(BATTERY)


def pinned_model(name: str, battery: Mapping[str, BatteryModel] = BATTERY,
                 backbones: Mapping[str, BatteryModel] = BACKBONES,
                 candidates: Mapping[str, BatteryModel] = CANDIDATES) -> BatteryModel | None:
    """The pin for ``name``: a battery member, else a backbone, else a candidate, else None."""
    return battery.get(name) or backbones.get(name) or candidates.get(name)


def tie_groups(battery: Mapping[str, BatteryModel] = BATTERY) -> dict[str, tuple[str, ...]]:
    """Models sharing one checkpoint string — the cross-modal guarantees.

    A shared space is valid iff the checkpoint strings match (§4.1); these
    groups are what that guarantee currently covers.
    """
    by_ckpt: dict[str, list[str]] = {}
    for m in battery.values():
        if m.checkpoint is not None:
            by_ckpt.setdefault(m.checkpoint, []).append(m.model)
    return {k: tuple(sorted(v)) for k, v in by_ckpt.items() if len(v) > 1}


def to_records(battery: Mapping[str, BatteryModel] = BATTERY) -> list[dict[str, Any]]:
    """The battery as plain dicts (JSON/parquet-ready), sorted by extractor."""
    order = list(EXTRACTOR_VERSIONS)
    rows = []
    for m in sorted(battery.values(), key=lambda x: (order.index(x.extractor), x.model)):
        rows.append(
            {
                "battery_version": BATTERY_VERSION,
                "model": m.model,
                "extractor": m.extractor,
                "extractor_version": EXTRACTOR_VERSIONS[m.extractor],
                "modality": m.modality,
                "kind": m.kind,
                "dim": m.dim,
                "checkpoint": m.checkpoint,
                "prefixes": list(m.prefixes),
                "window_sec": m.window_sec,
                "notes": m.notes,
                "attached": m.attached,
                "gates": list(m.gates),
                "backbone": m.backbone,
                "min_version": m.min_version,
            }
        )
    return rows


def _norm_ckpt(value: Any) -> str | None:
    if value is None or value == "None" or value == "":
        return None
    return str(value)


# A space-release coordinate (``space release project``): psytwill's own
# output, ``checkpoint`` = "<release>@<version>:<manifest stem>". It is derived
# FROM the battery, so the clamp on extractor inputs does not apply to it.
RELEASE_CHECKPOINT_RE = re.compile(r"^[^@\s]+@[^:\s]+:\S+\Z")  # \Z, not $ (trailing newline)


def is_release_model(extractor: str | None, entry: Any) -> bool:
    return (extractor == "psytwill" and isinstance(entry, Mapping)
            and bool(RELEASE_CHECKPOINT_RE.match(str(entry.get("checkpoint") or ""))))


def _check_one(sidecar: Mapping[str, Any], source: str, battery: Mapping[str, BatteryModel]) -> list[str]:
    out: list[str] = []
    extractor = sidecar.get("extractor")
    models = sidecar.get("models") or {}
    for name, entry in models.items():
        pinned = pinned_model(name, battery)
        if pinned is None and is_release_model(extractor, entry):
            continue
        if pinned is None:
            out.append(f"{source}: unknown_model {name} (not in battery {BATTERY_VERSION})")
            continue
        if not extractor and sidecar.get("schema_version"):
            # A sidecar that declares a §4.1 schema must name its extractor;
            # a legacy no-sidecar input (schema_version None) stays exempt.
            out.append(
                f"{source}: extractor_missing {name} (schema_version "
                f"{sidecar['schema_version']!r} declared, no extractor), "
                f"pinned to {pinned.extractor}"
            )
        elif extractor and extractor != pinned.extractor:
            out.append(
                f"{source}: extractor_mismatch {name} emitted by {extractor}, "
                f"pinned to {pinned.extractor}"
            )
        if not isinstance(entry, Mapping):
            out.append(f"{source}: malformed_entry {name} is {type(entry).__name__}, not a mapping")
            continue
        found = _norm_ckpt(entry.get("checkpoint"))
        if found != pinned.checkpoint:
            out.append(
                f"{source}: checkpoint_mismatch {name} found {found!r}, "
                f"pinned {pinned.checkpoint!r}"
            )
        if pinned.min_version is not None:
            found_v = sidecar.get("extractor_version")
            key = version_key(found_v)
            if key is None or _vcmp(key, version_key(pinned.min_version)) < 0:
                out.append(
                    f"{source}: version_below_floor {name} emitted by "
                    f"{extractor or pinned.extractor} {found_v!r}, floor {pinned.min_version}"
                )
        declared = entry.get("prefixes")
        if isinstance(declared, (str, bytes)) or (declared is not None and not isinstance(declared, Iterable)):
            out.append(f"{source}: prefix_mismatch {name} declared {declared!r} (not a list), "
                       f"pinned {list(pinned.prefixes)}")
        # a set, not a sequence: attribution is longest-prefix-first whatever the order
        elif declared is not None and sorted(map(str, declared)) != sorted(pinned.prefixes):
            out.append(
                f"{source}: prefix_mismatch {name} declared {list(declared)}, "
                f"pinned {list(pinned.prefixes)}"
            )
    return out


def check_sidecar(
    sidecar: Mapping[str, Any],
    *,
    source: str = "<sidecar>",
    battery: Mapping[str, BatteryModel] = BATTERY,
) -> list[str]:
    """Violations of the clamp in one sidecar; empty when it conforms.

    Accepts a §4.1 extractor sidecar (``models`` at the top level) or a
    psytwill group sidecar (``inputs`` list of per-cell summaries, each with
    its own ``extractor`` and ``models``). Each violation is one line naming
    the source, the kind (``unknown_model`` / ``extractor_missing`` /
    ``extractor_mismatch`` / ``malformed_entry`` / ``checkpoint_mismatch`` /
    ``version_below_floor`` / ``prefix_mismatch``), and the model.

    ``extractor_missing`` fires only on an entry that declares a
    ``schema_version`` (a §4.1 sidecar, or a group input summarised from
    one) yet names no ``extractor``. A legacy input with no sidecar records
    ``schema_version`` and ``extractor`` as null and keeps its exemption
    from the extractor check; its checkpoint and prefix checks still run.
    """
    if "inputs" in sidecar and isinstance(sidecar["inputs"], list):
        out: list[str] = []
        for i, inp in enumerate(sidecar["inputs"]):
            if isinstance(inp, Mapping):
                out += _check_one(inp, f"{source}#{inp.get('path', i)}", battery)
        return out
    return _check_one(sidecar, source, battery)


def models_seen(sidecars: Iterable[Mapping[str, Any]]) -> set[str]:
    """Model names emitted across sidecars (both shapes) — for the
    battery-side direction: which pinned models a store never wrote."""
    seen: set[str] = set()
    for sc in sidecars:
        if "inputs" in sc and isinstance(sc["inputs"], list):
            for inp in sc["inputs"]:
                if isinstance(inp, Mapping):
                    seen.update((inp.get("models") or {}).keys())
        else:
            seen.update((sc.get("models") or {}).keys())
    return seen


def check_registry(
    extractor: str,
    registry_names: Iterable[str],
    *,
    battery: Mapping[str, BatteryModel] = BATTERY,
    not_admitted: Mapping[str, Mapping[str, str]] = NOT_ADMITTED,
    backbones: Mapping[str, BatteryModel] = BACKBONES,
    candidates: Mapping[str, BatteryModel] = CANDIDATES,
) -> tuple[set[str], set[str]]:
    """Two-sided registry cross-check for one extractor.

    Returns ``(missing_from_battery, missing_from_registry)``: models the
    package ships that the battery has neither admitted, pinned as a backbone
    or a candidate, nor listed in ``not_admitted``, and pinned models the
    package no longer ships. Both
    empty means the clamp and the package agree.
    """
    if extractor not in EXTRACTOR_VERSIONS:
        raise BatteryError(f"unknown extractor {extractor!r}; battery covers {sorted(EXTRACTOR_VERSIONS)}")
    live = set(registry_names)
    pinned = {m.model for m in [*battery.values(), *backbones.values(), *candidates.values()]
              if m.extractor == extractor}
    return live - pinned - set(not_admitted.get(extractor, {})), pinned - live
