from tools.probe_plate_code_boundary import propose_boundary


def tokens(text, centers):
    return [
        {"character": char, "source_x_center": center}
        for char, center in zip(text, centers, strict=True)
    ]


def test_boundary_can_propose_either_prefix_length():
    assert propose_boundary("129001", tokens("129001", [0, 10, 35, 45, 55, 65])) == 2
    assert propose_boundary("129001", tokens("129001", [0, 25, 35, 45, 55, 65])) == 1


def test_boundary_rejects_ambiguous_gaps_and_different_token_reading():
    assert propose_boundary("129001", tokens("129001", [0, 24, 48, 58, 68, 78])) is None
    assert propose_boundary("129001", tokens("129007", [0, 10, 35, 45, 55, 65])) is None
    assert propose_boundary("129001", tokens("129001", [0, 10, 20, 44, 54, 64])) is None
