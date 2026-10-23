import math
from collections.abc import Sequence
from dataclasses import dataclass

from api.core.config import settings
from api.db_models.sculpture import SculptureDB
from api.routers.sculptures import extract_coordinates
from api.services.consensus import haversine_distance_meters

EXPECTED_EMBEDDING_DIM = 1280


@dataclass(frozen=True)
class CheckInVerificationResult:
    """
    Verification outcome of a user check-in attempt against a target sculpture.
    """

    is_valid: bool
    distance_meters: float
    is_distance_valid: bool
    similarity_score: float
    is_similarity_valid: bool
    rejection_reason: str | None = None


def cosine_similarity(vec1: Sequence[float], vec2: Sequence[float]) -> float:
    """
    Calculate the cosine similarity between two float vectors.
    Clamps the result to [0.0, 1.0] for domain visual confidence scoring.
    """
    if len(vec1) != len(vec2):
        raise ValueError(f"Vector dimensions do not match: {len(vec1)} vs {len(vec2)}")

    dot_product = sum(a * b for a, b in zip(vec1, vec2, strict=True))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))

    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0

    similarity = dot_product / (norm1 * norm2)
    return max(0.0, min(1.0, similarity))


def verify_coordinates(
    user_lat: float,
    user_lon: float,
    target_lat: float,
    target_lon: float,
    proximity_radius_m: float = settings.PROXIMITY_RADIUS_METERS,
) -> tuple[bool, float]:
    """
    Validate whether the user coordinates are within proximity_radius_m of the target.
    Returns (is_valid, distance_meters).
    """
    if not (-90.0 <= user_lat <= 90.0) or not (-180.0 <= user_lon <= 180.0):
        raise ValueError(f"Invalid user coordinates: lat={user_lat}, lon={user_lon}")
    if not (-90.0 <= target_lat <= 90.0) or not (-180.0 <= target_lon <= 180.0):
        raise ValueError(f"Invalid target coordinates: lat={target_lat}, lon={target_lon}")

    dist_m = haversine_distance_meters(user_lat, user_lon, target_lat, target_lon)
    return dist_m <= proximity_radius_m, dist_m


def verify_embedding(
    user_embedding: Sequence[float],
    target_embedding: Sequence[float],
    similarity_threshold: float = settings.SIMILARITY_THRESHOLD,
    expected_dim: int = EXPECTED_EMBEDDING_DIM,
) -> tuple[bool, float]:
    """
    Validate whether the client-provided embedding matches the target embedding
    above similarity_threshold.
    Returns (is_valid, similarity_score).
    """
    if len(user_embedding) != expected_dim:
        raise ValueError(
            f"Invalid user embedding dimension: expected {expected_dim}, got {len(user_embedding)}"
        )
    if len(target_embedding) != expected_dim:
        raise ValueError(
            f"Invalid target embedding dimension: expected {expected_dim}, got {len(target_embedding)}"
        )

    score = cosine_similarity(user_embedding, target_embedding)
    return score >= similarity_threshold, score


def verify_checkin(
    user_lat: float,
    user_lon: float,
    user_embedding: Sequence[float],
    target_lat: float,
    target_lon: float,
    target_embedding: Sequence[float],
    proximity_radius_m: float = settings.PROXIMITY_RADIUS_METERS,
    similarity_threshold: float = settings.SIMILARITY_THRESHOLD,
    expected_dim: int = EXPECTED_EMBEDDING_DIM,
) -> CheckInVerificationResult:
    """
    Core verification engine evaluating physical proximity and visual similarity
    for a check-in attempt.
    """
    is_dist_valid, dist_m = verify_coordinates(
        user_lat=user_lat,
        user_lon=user_lon,
        target_lat=target_lat,
        target_lon=target_lon,
        proximity_radius_m=proximity_radius_m,
    )

    is_sim_valid, sim_score = verify_embedding(
        user_embedding=user_embedding,
        target_embedding=target_embedding,
        similarity_threshold=similarity_threshold,
        expected_dim=expected_dim,
    )

    is_valid = is_dist_valid and is_sim_valid

    rejection_reason: str | None = None
    if not is_valid:
        reasons: list[str] = []
        if not is_dist_valid:
            reasons.append(
                f"Spatial distance {dist_m:.1f}m exceeds proximity threshold {proximity_radius_m:.1f}m"
            )
        if not is_sim_valid:
            reasons.append(
                f"Visual similarity score {sim_score:.4f} is below threshold {similarity_threshold:.2f}"
            )
        rejection_reason = "; ".join(reasons) + "."

    return CheckInVerificationResult(
        is_valid=is_valid,
        distance_meters=dist_m,
        is_distance_valid=is_dist_valid,
        similarity_score=sim_score,
        is_similarity_valid=is_sim_valid,
        rejection_reason=rejection_reason,
    )


def verify_sculpture_checkin(
    user_lat: float,
    user_lon: float,
    user_embedding: Sequence[float],
    sculpture: SculptureDB,
    proximity_radius_m: float = settings.PROXIMITY_RADIUS_METERS,
    similarity_threshold: float = settings.SIMILARITY_THRESHOLD,
    expected_dim: int = EXPECTED_EMBEDDING_DIM,
) -> CheckInVerificationResult:
    """
    Convenience wrapper to verify check-in against a SculptureDB entity.
    """
    target_lon, target_lat = extract_coordinates(sculpture.location)
    target_embedding = list(sculpture.embedding)

    return verify_checkin(
        user_lat=user_lat,
        user_lon=user_lon,
        user_embedding=user_embedding,
        target_lat=target_lat,
        target_lon=target_lon,
        target_embedding=target_embedding,
        proximity_radius_m=proximity_radius_m,
        similarity_threshold=similarity_threshold,
        expected_dim=expected_dim,
    )
