from src.caviar_tile_detection_screen import suppress_duplicates, tile_origins


def test_tiles_cover_full_frame_with_overlap():
    tiles = tile_origins(384, 288)
    assert len(tiles) == 9
    assert tiles[0] == (0, 0, 192, 144)
    assert tiles[-1] == (192, 144, 192, 144)
    assert tiles[4] == (96, 72, 192, 144)


def test_duplicate_suppression_retains_distinct_people():
    boxes = [[0, 0, 20, 20], [1, 1, 21, 21], [30, 0, 50, 20]]
    assert suppress_duplicates(boxes, [.9, .8, .7]) == [0, 2]
