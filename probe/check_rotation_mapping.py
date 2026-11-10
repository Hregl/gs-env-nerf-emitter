"""Regression check: eval-split-local frame index -> rotation id (Head scene).

The v3 eval render bug was that the renderer passed the eval-local index to the
rotater's train-order rotation table.  This check pins the correct mapping for
the 20 eval frames (9,19,...,189,198) and asserts the four rotation poses are
each present five times, so a future change to the split or the mapping fails
loudly instead of silently rendering the object at rotation 0.

Run:
    .venv/Scripts/python.exe probe/check_rotation_mapping.py
"""
import json
import sys

DATA = r"D:/projPaperNew/data/head/data/instant-ngp/head_in_staircase_v2_rotated/transforms.json"
EVAL_FRAMES = [9, 19, 29, 39, 49, 59, 69, 79, 89, 99,
               109, 119, 129, 139, 149, 159, 169, 179, 189, 198]


def main():
    frames = json.load(open(DATA))["frames"]
    rotations = [frames[i].get("rotation") for i in EVAL_FRAMES]
    expected = [0] * 5 + [90] * 5 + [180] * 5 + [270] * 5
    assert rotations == expected, (rotations, expected)
    unique = sorted(set(rotations))
    id_mapping = {v: i for i, v in enumerate(unique)}
    ids = [id_mapping[r] for r in rotations]
    print("eval frames :", EVAL_FRAMES)
    print("rotations   :", rotations)
    print("rotation ids:", ids)
    print("unique      :", unique, "counts", {r: rotations.count(r) for r in unique})
    assert unique == [0, 90, 180, 270]
    assert ids[:5] == [0] * 5 and ids[5:10] == [1] * 5
    assert ids[10:15] == [2] * 5 and ids[15:] == [3] * 5
    # local index 4 (global 49) must be rotation 0; local 5 (global 59) 90.
    assert rotations[4] == 0 and rotations[5] == 90
    print("OK: local->rotation mapping is the expected 5/5/5/5 split")


if __name__ == "__main__":
    main()
