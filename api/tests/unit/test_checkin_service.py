import uuid

import pytest
from geoalchemy2.elements import WKTElement

from api.db_models.sculpture import SculptureDB
from api.services.checkin import (
    EXPECTED_EMBEDDING_DIM,
    cosine_similarity,
    verify_checkin,
    verify_coordinates,
    verify_embedding,
    verify_sculpture_checkin,
)


def test_cosine_similarity_identical_vectors():
    vec = [0.5] * 10
    sim = cosine_similarity(vec, vec)
    assert abs(sim - 1.0) < 1e-6


def test_cosine_similarity_orthogonal_vectors():
    vec1 = [1.0, 0.0, 0.0]
    vec2 = [0.0, 1.0, 0.0]
    sim = cosine_similarity(vec1, vec2)
    assert abs(sim - 0.0) < 1e-6


def test_cosine_similarity_opposite_vectors_clamped_to_zero():
    vec1 = [1.0, 2.0, 3.0]
    vec2 = [-1.0, -2.0, -3.0]
    sim = cosine_similarity(vec1, vec2)
    # Cosine is -1.0, clamped to 0.0 for domain score
    assert sim == 0.0


def test_cosine_similarity_zero_vector():
    vec1 = [0.0, 0.0, 0.0]
    vec2 = [1.0, 2.0, 3.0]
    assert cosine_similarity(vec1, vec2) == 0.0
    assert cosine_similarity(vec1, vec1) == 0.0


def test_cosine_similarity_dimension_mismatch():
    with pytest.raises(ValueError, match="Vector dimensions do not match"):
        cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])


def test_verify_coordinates_within_proximity():
    # Points roughly ~5 meters apart on Boulevard del Río
    lat1, lon1 = 3.450143, -76.533282
    lat2, lon2 = 3.450175, -76.533282
    is_valid, dist = verify_coordinates(lat1, lon1, lat2, lon2, proximity_radius_m=15.0)
    assert is_valid is True
    assert dist < 10.0


def test_verify_coordinates_outside_proximity():
    # Points ~160 meters apart
    lat1, lon1 = 3.450143, -76.533282
    lat2, lon2 = 3.451600, -76.532600
    is_valid, dist = verify_coordinates(lat1, lon1, lat2, lon2, proximity_radius_m=15.0)
    assert is_valid is False
    assert dist > 150.0


def test_verify_coordinates_invalid_bounds():
    with pytest.raises(ValueError, match="Invalid user coordinates"):
        verify_coordinates(95.0, -76.53, 3.45, -76.53)

    with pytest.raises(ValueError, match="Invalid target coordinates"):
        verify_coordinates(3.45, -76.53, 3.45, 190.0)


def test_verify_embedding_success_and_failure():
    target = [0.1] * EXPECTED_EMBEDDING_DIM
    # Identical embedding
    is_valid, score = verify_embedding(
        target, target, similarity_threshold=0.65, expected_dim=EXPECTED_EMBEDDING_DIM
    )
    assert is_valid is True
    assert abs(score - 1.0) < 1e-6

    # Orthogonal / low similarity embedding
    low_sim = [1.0 if i == 0 else 0.0 for i in range(EXPECTED_EMBEDDING_DIM)]
    low_sim_target = [1.0 if i == 1 else 0.0 for i in range(EXPECTED_EMBEDDING_DIM)]
    is_valid, score = verify_embedding(
        low_sim, low_sim_target, similarity_threshold=0.65, expected_dim=EXPECTED_EMBEDDING_DIM
    )
    assert is_valid is False
    assert score == 0.0


def test_verify_embedding_invalid_dimension():
    target = [0.1] * EXPECTED_EMBEDDING_DIM
    short_vec = [0.1] * 500
    with pytest.raises(ValueError, match="Invalid user embedding dimension"):
        verify_embedding(short_vec, target)

    with pytest.raises(ValueError, match="Invalid target embedding dimension"):
        verify_embedding(target, short_vec)


def test_verify_checkin_all_valid():
    lat, lon = 3.450143, -76.533282
    vec = [0.1] * EXPECTED_EMBEDDING_DIM

    result = verify_checkin(
        user_lat=lat,
        user_lon=lon,
        user_embedding=vec,
        target_lat=lat,
        target_lon=lon,
        target_embedding=vec,
        proximity_radius_m=15.0,
        similarity_threshold=0.65,
    )

    assert result.is_valid is True
    assert result.is_distance_valid is True
    assert result.is_similarity_valid is True
    assert result.distance_meters == 0.0
    assert abs(result.similarity_score - 1.0) < 1e-6
    assert result.rejection_reason is None


def test_verify_checkin_distance_invalid_only():
    user_lat, user_lon = 3.451600, -76.532600  # ~160m away
    target_lat, target_lon = 3.450143, -76.533282
    vec = [0.1] * EXPECTED_EMBEDDING_DIM

    result = verify_checkin(
        user_lat=user_lat,
        user_lon=user_lon,
        user_embedding=vec,
        target_lat=target_lat,
        target_lon=target_lon,
        target_embedding=vec,
        proximity_radius_m=15.0,
        similarity_threshold=0.65,
    )

    assert result.is_valid is False
    assert result.is_distance_valid is False
    assert result.is_similarity_valid is True
    assert result.rejection_reason is not None
    assert "exceeds proximity threshold" in result.rejection_reason
    assert "Visual similarity score" not in result.rejection_reason


def test_verify_checkin_both_invalid():
    user_lat, user_lon = 3.451600, -76.532600  # ~160m away
    target_lat, target_lon = 3.450143, -76.533282

    user_vec = [1.0 if i == 0 else 0.0 for i in range(EXPECTED_EMBEDDING_DIM)]
    target_vec = [1.0 if i == 1 else 0.0 for i in range(EXPECTED_EMBEDDING_DIM)]

    result = verify_checkin(
        user_lat=user_lat,
        user_lon=user_lon,
        user_embedding=user_vec,
        target_lat=target_lat,
        target_lon=target_lon,
        target_embedding=target_vec,
        proximity_radius_m=15.0,
        similarity_threshold=0.65,
    )

    assert result.is_valid is False
    assert result.is_distance_valid is False
    assert result.is_similarity_valid is False
    assert result.rejection_reason is not None
    assert "exceeds proximity threshold" in result.rejection_reason
    assert "Visual similarity score" in result.rejection_reason


def test_verify_sculpture_checkin_wrapper():
    target_lat, target_lon = 3.450143, -76.533282
    point = WKTElement(f"POINT({target_lon} {target_lat})", srid=4326)
    vec = [0.05] * EXPECTED_EMBEDDING_DIM

    sculpture = SculptureDB(
        id=uuid.uuid4(),
        name="El Gato del Río",
        artist="Hernando Tejada",
        year=1996,
        description="Iconic bronze cat",
        audio_url=None,
        unlocked_content="Cali river legend",
        status="on-site",
        location=point,
        embedding=vec,
    )

    # Check-in right at location with identical embedding
    result = verify_sculpture_checkin(
        user_lat=target_lat,
        user_lon=target_lon,
        user_embedding=vec,
        sculpture=sculpture,
        proximity_radius_m=15.0,
        similarity_threshold=0.65,
    )

    assert result.is_valid is True
    assert result.is_distance_valid is True
    assert result.is_similarity_valid is True
    assert result.rejection_reason is None
