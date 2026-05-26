from audio_pipeline.scoring import score_transcript, problem_segments
from tests.conftest import make_result, make_segment


def test_clean_speech_scores_positive():
    result = make_result(
        segments=[
            make_segment(avg_logprob=-0.2, no_speech_prob=0.05, compression_ratio=1.4),
            make_segment(avg_logprob=-0.15, no_speech_prob=0.02, compression_ratio=1.3),
        ]
    )
    score = score_transcript(result)
    assert score.composite > 0.5
    assert score.bad_segment_count == 0


def test_noisy_audio_scores_lower_than_clean():
    clean = make_result(
        segments=[make_segment(avg_logprob=-0.2, no_speech_prob=0.05, compression_ratio=1.4)]
    )
    noisy = make_result(
        segments=[make_segment(avg_logprob=-0.8, no_speech_prob=0.4, compression_ratio=1.6)]
    )
    assert score_transcript(clean).composite > score_transcript(noisy).composite


def test_compression_loop_penalized():
    looped = make_result(
        segments=[make_segment(avg_logprob=-0.2, compression_ratio=3.5)]
    )
    normal = make_result(
        segments=[make_segment(avg_logprob=-0.2, compression_ratio=1.4)]
    )
    assert score_transcript(normal).composite > score_transcript(looped).composite


def test_empty_segments_is_neutral_bad():
    result = make_result(segments=[])
    score = score_transcript(result)
    assert score.composite < 0
    assert score.total_segments == 0


def test_problem_segments_flags_high_no_speech():
    result = make_result(
        segments=[
            make_segment(no_speech_prob=0.1),       # clean
            make_segment(no_speech_prob=0.85),      # garbage
            make_segment(avg_logprob=-1.2),         # very low confidence
        ]
    )
    bad = problem_segments(result)
    assert len(bad) == 2
