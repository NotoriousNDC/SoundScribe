"""Iterative cleaning + transcription loop.

Public entry point: `clean_and_transcribe(path, client=None, **kwargs)`.

Strategy
--------
For each preprocessing candidate, preprocess → transcribe → score. Keep
the highest-scoring result. For files longer than `segment_threshold_sec`,
split into overlapping chunks and:

  1. Run the full candidate search on the first chunk (cheap proxy for
     "what does this recording need?").
  2. Apply the winning config to every remaining chunk.
  3. For any chunk whose score is still below `rescue_score_threshold`,
     fall back to the runner-up config and keep whichever transcript scores
     better.

The result carries the winning config name(s), per-candidate scores, and
the stitched transcript.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from typing import Callable, Dict, List, Optional, Sequence

from .api_client import TranscriptionResult, WhisperClient
from .preprocessing import (
    DEFAULT_CANDIDATES,
    REFINEMENT_FILTERS,
    PreprocessConfig,
    RefinementFilter,
    cleaned_audio,
    filter_already_present,
    stack_filter,
)
from .scoring import TranscriptScore, score_transcript
from .segmentation import Chunk, cleanup_chunks, split_audio

log = logging.getLogger(__name__)


@dataclasses.dataclass
class CandidateOutcome:
    config_name: str
    score: TranscriptScore
    result: TranscriptionResult


@dataclasses.dataclass
class OptimizationResult:
    text: str
    winning_config: str
    score: TranscriptScore
    per_candidate: List[CandidateOutcome]
    per_chunk: List["ChunkOutcome"] = dataclasses.field(default_factory=list)
    language: Optional[str] = None
    duration: Optional[float] = None
    refinement_history: List["RefinementStep"] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class ChunkOutcome:
    chunk_index: int
    winning_config: str
    score: TranscriptScore
    text: str


@dataclasses.dataclass
class RefinementStep:
    """One round of recursive refinement: which filter was stacked, what it
    scored, and whether it was accepted (improved over the previous winner).
    """
    depth: int
    config_name: str
    score: TranscriptScore
    accepted: bool


# Type alias for dependency injection in tests.
TranscribeFn = Callable[[str, str, Optional[str]], TranscriptionResult]
# (config_name, file_path, language) -> TranscriptionResult


def _default_transcribe_fn(client: WhisperClient) -> TranscribeFn:
    def _fn(config_name: str, path: str, language: Optional[str]) -> TranscriptionResult:
        log.debug("transcribing %s under config %s", path, config_name)
        return client.transcribe(path, language=language)

    return _fn


def _search_configs(
    input_path: str,
    candidates: Sequence[PreprocessConfig],
    transcribe_fn: TranscribeFn,
    language: Optional[str],
) -> List[CandidateOutcome]:
    outcomes: List[CandidateOutcome] = []
    for config in candidates:
        try:
            with cleaned_audio(config, input_path) as cleaned_path:
                result = transcribe_fn(config.name, cleaned_path, language)
        except Exception as exc:
            # A single ffmpeg-filter failure (e.g. arnndn model missing) must
            # not abort the whole search; just log and move on.
            log.warning("config %s failed: %s", config.name, exc)
            continue
        score = score_transcript(result)
        outcomes.append(CandidateOutcome(config.name, score, result))
        log.info(
            "config=%s score=%.3f logprob=%.3f no_speech=%.3f "
            "max_compression=%.2f bad=%d/%d",
            config.name,
            score.composite,
            score.mean_logprob,
            score.mean_no_speech,
            score.max_compression,
            score.bad_segment_count,
            score.total_segments,
        )
    if not outcomes:
        raise RuntimeError("All preprocessing candidates failed.")
    outcomes.sort(key=lambda o: o.score.composite, reverse=True)
    _log_ranking(outcomes)
    return outcomes


def _log_ranking(outcomes: List[CandidateOutcome]) -> None:
    """Emit a sorted table so the operator can see at a glance which chains
    survived this file's noise profile.
    """
    if not log.isEnabledFor(logging.INFO):
        return
    header = (
        f"{'rank':>4}  {'config':<28}  {'score':>7}  {'logprob':>8}  "
        f"{'no_speech':>9}  {'max_cr':>7}  {'bad':>9}"
    )
    log.info("candidate ranking:")
    log.info(header)
    log.info("-" * len(header))
    for i, oc in enumerate(outcomes, start=1):
        s = oc.score
        bad = f"{s.bad_segment_count}/{s.total_segments}"
        log.info(
            "%4d  %-28s  %7.3f  %8.3f  %9.3f  %7.2f  %9s",
            i,
            oc.config_name[:28],
            s.composite,
            s.mean_logprob,
            s.mean_no_speech,
            s.max_compression,
            bad,
        )


def _config_by_name(name: str, candidates: Sequence[PreprocessConfig]) -> PreprocessConfig:
    for c in candidates:
        if c.name == name:
            return c
    raise KeyError(name)


def _recursive_refine(
    input_path: str,
    winner_config: PreprocessConfig,
    winner_outcome: CandidateOutcome,
    transcribe_fn: TranscribeFn,
    language: Optional[str],
    max_depth: int,
    min_improvement: float,
    refinements: Sequence[RefinementFilter] = REFINEMENT_FILTERS,
) -> tuple:
    """Stack refinement filters on top of `winner_config` and re-score.

    At each depth, every refinement filter not already in the chain is
    appended (one at a time), the resulting chain is run end-to-end, and
    the best stacked candidate is compared to the current winner. If it
    improves the composite score by more than `min_improvement`, it
    becomes the new current winner and we recurse. Otherwise we stop.

    Returns (final_config, final_outcome, history).
    """
    current_config = winner_config
    current_outcome = winner_outcome
    history: List[RefinementStep] = []

    for depth in range(1, max_depth + 1):
        attempts: List[tuple] = []  # (RefinementFilter, stacked_config, outcome)
        for refinement in refinements:
            if filter_already_present(current_config, refinement.token):
                continue
            stacked = stack_filter(current_config, refinement)
            try:
                with cleaned_audio(stacked, input_path) as cleaned_path:
                    result = transcribe_fn(stacked.name, cleaned_path, language)
            except Exception as exc:
                log.warning("refinement %s failed: %s", stacked.name, exc)
                continue
            score = score_transcript(result)
            outcome = CandidateOutcome(stacked.name, score, result)
            attempts.append((refinement, stacked, outcome))
            log.info(
                "refine depth=%d config=%s score=%.3f (current %.3f)",
                depth,
                stacked.name,
                score.composite,
                current_outcome.score.composite,
            )

        if not attempts:
            log.info("recursive refinement: no more refinements to try at depth %d", depth)
            break

        # Pick the best stacked attempt at this depth.
        best_refinement, best_config, best_outcome = max(
            attempts, key=lambda a: a[2].score.composite
        )
        improvement = best_outcome.score.composite - current_outcome.score.composite

        for _, stacked_cfg, attempt_outcome in attempts:
            accepted = (
                stacked_cfg.name == best_config.name
                and improvement > min_improvement
            )
            history.append(
                RefinementStep(
                    depth=depth,
                    config_name=attempt_outcome.config_name,
                    score=attempt_outcome.score,
                    accepted=accepted,
                )
            )

        if improvement <= min_improvement:
            log.info(
                "recursive refinement stalled at depth %d (best %.3f vs current %.3f, "
                "improvement=%.3f <= %.3f)",
                depth,
                best_outcome.score.composite,
                current_outcome.score.composite,
                improvement,
                min_improvement,
            )
            break

        log.info(
            "recursive refinement: accepting %s at depth %d (improvement %.3f)",
            best_config.name,
            depth,
            improvement,
        )
        current_config = best_config
        current_outcome = best_outcome

    return current_config, current_outcome, history


def _stitch_chunks(chunks: List[ChunkOutcome]) -> str:
    return "\n".join(c.text.strip() for c in chunks if c.text.strip())


def clean_and_transcribe(
    input_path: str,
    client: Optional[WhisperClient] = None,
    *,
    candidates: Optional[Sequence[PreprocessConfig]] = None,
    language: Optional[str] = None,
    segment_threshold_sec: float = 600.0,
    segment_length_sec: float = 300.0,
    segment_overlap_sec: float = 2.0,
    rescue_score_threshold: float = 0.2,
    transcribe_fn: Optional[TranscribeFn] = None,
    recursive: bool = False,
    max_recursion_depth: int = 3,
    min_improvement: float = 0.02,
) -> OptimizationResult:
    """Find the best preprocessing config for `input_path` and transcribe it.

    Parameters
    ----------
    input_path:
        Path to the audio file on disk.
    client:
        A `WhisperClient`. Required unless `transcribe_fn` is supplied (tests
        pass their own transcribe_fn to avoid hitting the API).
    candidates:
        Preprocessing recipes to evaluate. Defaults to DEFAULT_CANDIDATES.
    segment_threshold_sec:
        Files longer than this are split into chunks before optimizing.
    rescue_score_threshold:
        Per-chunk score below this triggers a retry with the runner-up
        config.
    recursive:
        After picking the base-search winner, stack refinement filters one
        at a time and keep whichever stacked chain improves the score by
        more than `min_improvement`. Stops at `max_recursion_depth` or when
        improvement stalls. Each accepted stack costs one extra API call
        per refinement filter tried at that depth (~6).
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(input_path)

    candidates = list(candidates) if candidates is not None else list(DEFAULT_CANDIDATES)
    if not candidates:
        raise ValueError("Need at least one preprocessing candidate.")

    if transcribe_fn is None:
        if client is None:
            client = WhisperClient()
        transcribe_fn = _default_transcribe_fn(client)

    # Long-file path: chunk + optimize-on-first-chunk + apply to rest.
    chunks: List[Chunk] = []
    try:
        chunks = split_audio(
            input_path,
            chunk_seconds=segment_length_sec,
            overlap_seconds=segment_overlap_sec,
        )
    except Exception as exc:  # ffprobe missing, etc. — fall back to single-file mode.
        log.info("segmentation skipped: %s", exc)
        chunks = []

    if not chunks or _short_enough(input_path, segment_threshold_sec, chunks):
        return _single_file_optimize(
            input_path,
            candidates,
            transcribe_fn,
            language,
            recursive=recursive,
            max_recursion_depth=max_recursion_depth,
            min_improvement=min_improvement,
        )

    return _multi_chunk_optimize(
        chunks=chunks,
        candidates=candidates,
        transcribe_fn=transcribe_fn,
        language=language,
        rescue_score_threshold=rescue_score_threshold,
        recursive=recursive,
        max_recursion_depth=max_recursion_depth,
        min_improvement=min_improvement,
    )


def _short_enough(input_path: str, threshold: float, chunks: List[Chunk]) -> bool:
    if not chunks:
        return True
    total = max(c.end for c in chunks)
    return total <= threshold


def _single_file_optimize(
    input_path: str,
    candidates: Sequence[PreprocessConfig],
    transcribe_fn: TranscribeFn,
    language: Optional[str],
    *,
    recursive: bool = False,
    max_recursion_depth: int = 3,
    min_improvement: float = 0.02,
) -> OptimizationResult:
    outcomes = _search_configs(input_path, candidates, transcribe_fn, language)
    winner = outcomes[0]
    refinement_history: List[RefinementStep] = []

    if recursive:
        winner_cfg = _config_by_name(winner.config_name, candidates)
        final_cfg, final_outcome, refinement_history = _recursive_refine(
            input_path,
            winner_cfg,
            winner,
            transcribe_fn,
            language,
            max_depth=max_recursion_depth,
            min_improvement=min_improvement,
        )
        winner = final_outcome

    return OptimizationResult(
        text=winner.result.text,
        winning_config=winner.config_name,
        score=winner.score,
        per_candidate=outcomes,
        language=winner.result.language,
        duration=winner.result.duration,
        refinement_history=refinement_history,
    )


def _multi_chunk_optimize(
    *,
    chunks: List[Chunk],
    candidates: Sequence[PreprocessConfig],
    transcribe_fn: TranscribeFn,
    language: Optional[str],
    rescue_score_threshold: float,
    recursive: bool = False,
    max_recursion_depth: int = 3,
    min_improvement: float = 0.02,
) -> OptimizationResult:
    try:
        first = chunks[0]
        first_outcomes = _search_configs(first.path, candidates, transcribe_fn, language)
        winning_outcome = first_outcomes[0]
        runner_up = first_outcomes[1] if len(first_outcomes) > 1 else None
        winning_cfg = _config_by_name(winning_outcome.config_name, candidates)
        runner_cfg = (
            _config_by_name(runner_up.config_name, candidates)
            if runner_up is not None
            else None
        )

        refinement_history: List[RefinementStep] = []
        if recursive:
            # Refine the chain on the first chunk (cheap proxy for "what does
            # this recording need?"), then apply the refined chain to the
            # rest of the chunks.
            winning_cfg, winning_outcome, refinement_history = _recursive_refine(
                first.path,
                winning_cfg,
                winning_outcome,
                transcribe_fn,
                language,
                max_depth=max_recursion_depth,
                min_improvement=min_improvement,
            )

        per_chunk: List[ChunkOutcome] = [
            ChunkOutcome(
                chunk_index=first.index,
                winning_config=winning_outcome.config_name,
                score=winning_outcome.score,
                text=winning_outcome.result.text,
            )
        ]

        for chunk in chunks[1:]:
            with cleaned_audio(winning_cfg, chunk.path) as cleaned_path:
                result = transcribe_fn(winning_cfg.name, cleaned_path, language)
            score = score_transcript(result)
            chosen_name = winning_cfg.name
            chosen_text = result.text
            chosen_score = score

            if score.composite < rescue_score_threshold and runner_cfg is not None:
                with cleaned_audio(runner_cfg, chunk.path) as cleaned_path:
                    rescue = transcribe_fn(runner_cfg.name, cleaned_path, language)
                rescue_score = score_transcript(rescue)
                if rescue_score.composite > score.composite:
                    chosen_name = runner_cfg.name
                    chosen_text = rescue.text
                    chosen_score = rescue_score

            per_chunk.append(
                ChunkOutcome(
                    chunk_index=chunk.index,
                    winning_config=chosen_name,
                    score=chosen_score,
                    text=chosen_text,
                )
            )

        stitched = _stitch_chunks(per_chunk)
        return OptimizationResult(
            text=stitched,
            winning_config=winning_outcome.config_name,
            score=winning_outcome.score,
            per_candidate=first_outcomes,
            per_chunk=per_chunk,
            language=winning_outcome.result.language,
            duration=max(c.end for c in chunks),
            refinement_history=refinement_history,
        )
    finally:
        cleanup_chunks(chunks)
